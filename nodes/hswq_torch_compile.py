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
  which makes ``utils`` resolve to ComfyUI's ``utils`` package again. Thread count,
  autotuning and every other inductor setting are left as torch and ComfyUI ship
  them.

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
_CRASH_LOG_FILE = None


def _enable_native_crash_log() -> None:
    """Write native crash stacks to ``ComfyUI/user/hswq_torch_compile_crash.log``.

    A process that dies inside inductor / CUDA leaves nothing in ``comfyui.log``:
    the log stops at the last dynamo warning and no Python traceback is printed.
    ``faulthandler`` writes the stack of every thread straight to an OS file
    descriptor on SIGSEGV / SIGABRT / Windows SEH exceptions, so the stack survives
    the process.
    """
    global _CRASH_LOG_FILE
    if _CRASH_LOG_FILE is not None:
        return
    try:
        import faulthandler
        import time

        import folder_paths

        path = os.path.join(folder_paths.get_user_directory(), "hswq_torch_compile_crash.log")
        f = open(path, "a", encoding="utf-8", buffering=1)
        f.write(f"\n===== session pid={os.getpid()} {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n")
        f.flush()
        faulthandler.enable(file=f, all_threads=True)
        _CRASH_LOG_FILE = f
        logger.info("[HSWQ TorchCompile] native crash stacks -> %s", path)
    except Exception as exc:
        logger.warning("[HSWQ TorchCompile] crash log unavailable: %s", exc)


def _log_inductor_state(tag: str) -> None:
    """Record the inductor settings in effect, also into the crash log."""
    try:
        import torch._inductor.config as ic

        line = (
            f"[HSWQ TorchCompile] {tag}: compile_threads={ic.compile_threads} "
            f"max_autotune={ic.max_autotune} max_autotune_gemm={ic.max_autotune_gemm} "
            f"autotune_in_subproc={getattr(ic, 'autotune_in_subproc', None)} "
            f"worker_start_method={getattr(ic, 'worker_start_method', None)} "
            f"dynamo_cache_size_limit={torch._dynamo.config.cache_size_limit}"
        )
        logger.info(line)
        if _CRASH_LOG_FILE is not None:
            _CRASH_LOG_FILE.write(line + "\n")
            _CRASH_LOG_FILE.flush()
    except Exception as exc:
        logger.warning("[HSWQ TorchCompile] inductor state unavailable: %s", exc)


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


_CAST_STREAM_PATCHED = False


_INT8_OPAQUE_PATCHED = False
_LINEAR_INPUT_ACT_OPAQUE_PATCHED = False
_PREFETCH_POP_OPAQUE_PATCHED = False


def _patch_prefetch_queue_pop_for_compile() -> bool:
    """Make ``comfy.model_prefetch.prefetch_queue_pop`` opaque to dynamo.

    That function owns the CUDA stream for aimdo's allocation graph: it creates
    ``torch.cuda.Stream``, calls ``malloc_graph.pause()`` / ``resume()``, and enters
    ``malloc_graph.use_stream(capture_stream)``. dynamo traced into it and recompiled
    on every call until it gave up::

        W1210 23:22:15 torch._dynamo hit config.recompile_limit (64)
          function: 'torch_dynamo_resume_in_prefetch_queue_pop_at_227'
                    (comfy/model_prefetch.py)
          last reason: 62/0: Cache line invalidated because L['___stack0'] got deallocated

    Once the limit is hit dynamo falls back to eager for that frame, and the run died
    with ``Windows fatal exception: code 0x80000003`` in
    ``c10::cuda::warn_or_error_on_sync`` / ``StorageImpl::~StorageImpl``.

    Marking it opaque is the shape PyTorch asks for with a custom kernel: dynamo stops
    at the call, the prefetch and the allocation graph run eagerly, and everything
    around them stays compiled. No arithmetic changes.
    """
    global _PREFETCH_POP_OPAQUE_PATCHED
    if _PREFETCH_POP_OPAQUE_PATCHED:
        return True

    try:
        import comfy.model_prefetch as _mp
    except Exception as exc:
        logger.warning("[HSWQ TorchCompile] comfy.model_prefetch unavailable: %s", exc)
        return False

    stock = getattr(_mp, "prefetch_queue_pop", None)
    if stock is None:
        return False
    if getattr(stock, "_hswq_opaque_prefetch_pop", False):
        _PREFETCH_POP_OPAQUE_PATCHED = True
        return True

    opaque = torch._dynamo.disable(stock)
    opaque._hswq_opaque_prefetch_pop = True  # type: ignore[attr-defined]
    opaque._hswq_stock_prefetch_pop = stock  # type: ignore[attr-defined]
    _mp.prefetch_queue_pop = opaque
    _PREFETCH_POP_OPAQUE_PATCHED = True
    logger.info(
        "[HSWQ TorchCompile] comfy.model_prefetch.prefetch_queue_pop is opaque to "
        "dynamo (it owns the allocation graph's CUDA stream)"
    )
    return True


def _patch_linear_input_act_for_compile() -> bool:
    """Make ``comfy.ops.linear_input_act`` opaque to dynamo.

    MOSS-Image calls ``comfy.ops.linear_input_act(self.proj["ffn_down"], y, "situ")``
    in every ``Block.forward`` (``comfy/ldm/moss_image/model.py`` L155). When
    dynamo traces into ``comfy.ops.linear_input_act`` / ``CastBiasWeightContext``
    before hitting ``comfy_kitchen.int8_linear``, the compiled output diverges
    from eager (measured on ``Block 0`` ``ffn_down`` with ``situ``:
    ``rel_l2=1.368`` vs eager, ``0.0`` when opaque). Marking
    ``comfy.ops.linear_input_act`` opaque keeps the fused ConvRot + ``situ``
    quantization path intact while leaving the rest of the block compiled.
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


def _patch_int8_linear_for_compile() -> bool:
    """Make ``comfy_kitchen.int8_linear`` opaque to dynamo, as PyTorch asks for.

    ``comfy_kitchen``'s INT8 GEMM hands its tensors to a nanobind kernel through
    ``tensor.__dlpack__(stream=-1)`` (``comfy_kitchen/backends/cuda/__init__.py`` L622).
    dynamo traces into that call and applies ``__dlpack__`` to a FakeTensor, which has
    no data pointer. Measured on the MOSS-Image ConvRot INT8 pack::

        torch._dynamo.exc.TorchRuntimeError: RuntimeError when making fake tensor call
          call_method __dlpack__(*(FakeTensor(..., size=(1088, 16384), dtype=torch.bfloat16),),
                                 **{'stream': -1}): got RuntimeError("Cannot access data
          pointer of Tensor (e.g. FakeTensor, FunctionalTensor). If you're using
          torch.compile/export/fx, it is likely that we are erroneously tracing into a
          custom kernel. To fix this, please wrap the custom kernel into an opaque
          custom op.")
          from user code:
            comfy_kitchen/__init__.py:1186  return impl(**kwargs)
            comfy_kitchen/backends/cuda/__init__.py:2280  _wrap_for_dlpack(x_2d)

    PyTorch's own message names the fix: make the custom kernel opaque. This marks the
    ``comfy_kitchen.int8_linear`` Python entry point as such, so dynamo stops at it and
    the GEMM runs eagerly inside the compiled graph. Every other operation in the block
    is still compiled, and no arithmetic is changed.
    """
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


def _patch_cast_bias_weight_for_compile() -> bool:
    """Kept as a no-op: ``comfy.ops.cast_bias_weight`` is used exactly as ComfyUI ships it.

    This used to wrap ``cast_bias_weight`` and force ``offloadable=False`` while
    ``torch.compiler.is_compiling()`` was true, padding the two-slot return to three.

    ``comfy.model_management.get_offload_stream`` already returns ``None`` when
    ``torch.compiler.is_compiling()`` is true, so ComfyUI itself does not hand an
    offload stream to a traced cast. The wrapper added nothing there and removed
    something: with ``offloadable=False`` the caller unpacks ``(weight, bias, None)``,
    ``uncast_bias_weight`` reaches ``uncast_weights(None)`` and returns immediately, so
    the ``PENDING_VBAR_CASTS`` pop and the ``vbar_unpin`` that the real uncast performs
    never run. Measured: a MOSS-Image run in that state died with
    ``Windows fatal exception: code 0x80000003`` in
    ``c10::cuda::warn_or_error_on_sync`` / ``StorageImpl::~StorageImpl``.

    No cast or uncast function is replaced here.
    """
    global _CAST_STREAM_PATCHED
    _CAST_STREAM_PATCHED = True
    return False


def _protect_moss_malloc_graph(diffusion_model) -> bool:
    """MOSS only: open a fresh aimdo allocation graph on every ``malloc_graph_begin``.

    ``comfy/ldm/moss_image/model.py`` opens the allocation graph with
    ``malloc_graph_begin()`` (L260) and closes it with ``malloc_graph_end()`` (L271).
    When anything in the block loop raises, the close never runs: the Python side keeps
    a scope the C++ side has already dropped, and the next run's
    ``malloc_graph.iterate()`` pops an empty C++ stack. ``comfy_aimdo`` returns 0 there
    and raises ``RuntimeError: aimdo memory compile error``. Measured with the real
    ``iterate`` logic: a completed run ends balanced (``cpp=0``, ``scopes=[]``), a run
    that leaves the loop early ends at ``cpp=2`` with ``scopes=['block']``, and pushing
    onto that stale graph only makes it worse (``cpp=3``).

    ``malloc_graph_begin`` reuses the thread's graph when one exists and pushes onto
    it. This node replaces it, for calls made from MOSS-Image's ``_forward`` only, with
    a version that drops any leftover graph first so every forward starts from a fresh
    record. Measured: the next begin then starts at ``cpp=0`` / ``scopes=[]`` instead
    of inheriting the stale scope.

    The replacement is decided per call from the caller's module, so every other model
    family keeps the stock ``malloc_graph_begin``. ``comfy/model_prefetch.py`` itself is
    not edited, and torch.compile is applied through ``set_torch_compile_wrapper``
    exactly as ComfyUI provides it.
    """
    global _MOSS_FORWARD_PROTECTED
    if not _is_moss_image_model(diffusion_model):
        return False
    if _MOSS_FORWARD_PROTECTED:
        return True

    try:
        import comfy.model_prefetch as _mp
    except Exception as exc:
        logger.warning(
            "[HSWQ TorchCompile] comfy.model_prefetch unavailable: %s", exc
        )
        return False

    stock_begin = _mp.malloc_graph_begin

    def _malloc_graph_begin_fresh_impl(device):
        """MOSS ``_forward`` only: start from a clean allocation graph."""
        frame = sys._getframe(1)
        if frame.f_code.co_filename.replace("\\", "/").endswith(
            "comfy/ldm/moss_image/model.py"
        ):
            thread_id = _mp.threading.get_ident()
            if thread_id in _mp.MALLOC_GRAPHS:
                try:
                    _mp.cleanup_malloc_graph()
                except Exception:
                    logger.warning(
                        "[HSWQ TorchCompile] stale MOSS allocation graph could not be "
                        "dropped before a new forward", exc_info=True,
                    )
        return stock_begin(device)

    # Opaque to dynamo. ``malloc_graph_begin`` hands ``current_stream(device)`` to
    # ``comfy_aimdo.malloc_graph.record``, which reads ``stream.cuda_stream``. Traced by
    # dynamo, ``current_stream`` yields a ``torch.Stream`` that has no ``cuda_stream``
    # (measured: eager returns ``torch.cuda.Stream``), and record raises
    # ``AttributeError: 'torch.Stream' object has no attribute 'cuda_stream'``.
    malloc_graph_begin_fresh = torch._dynamo.disable(_malloc_graph_begin_fresh_impl)

    if getattr(_mp.malloc_graph_begin, "_hswq_moss_fresh_begin", False):
        _MOSS_FORWARD_PROTECTED = True
        return True
    malloc_graph_begin_fresh._hswq_moss_fresh_begin = True  # type: ignore[attr-defined]
    _mp.malloc_graph_begin = malloc_graph_begin_fresh
    _MOSS_FORWARD_PROTECTED = True
    logger.info(
        "[HSWQ TorchCompile] MOSS-Image: every forward starts from a fresh aimdo "
        "allocation graph (other model families keep the stock begin)"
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


def _apply_moss_inner_forward_compile(m, diffusion_model, compile_kwargs) -> None:
    """MOSS whole_model: compile ``MOSSImage._forward`` instead of ``MOSSImage.forward``.

    ``MOSSImage.forward`` (comfy/ldm/moss_image/model.py L213) runs the DIFFUSION_MODEL
    wrapper chain before ``_forward``. With ``torch.compile(diffusion_model)`` dynamo traces
    that chain, including EasyCache's ``easycache_forward_wrapper``, whose
    ``is_past_end_timestep`` does ``(timestep[0] > end_t).item()``. Measured in
    ``user/comfyui.log``: the very first frame ``[0/0]`` graph-breaks on that ``.item()``
    and the process dies right after, in all three runs.

    The wrapper chain is Python-side sampler logic and has nothing to compile. This
    compiles the bound ``_forward`` only and installs it on the instance while the
    APPLY_MODEL wrapper runs, so ``forward`` and every DIFFUSION_MODEL wrapper stay eager.
    """
    from comfy.patcher_extension import WrappersMP
    from comfy_api.torch_helpers import torch_compile as _tc

    m.remove_wrappers_with_key(WrappersMP.APPLY_MODEL, _tc.COMPILE_KEY)
    compiled_forward = torch.compile(diffusion_model._forward, **compile_kwargs)

    def _apply_moss_inner_compile_wrapper(executor, *args, **kwargs):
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
        WrappersMP.APPLY_MODEL, _tc.COMPILE_KEY, _apply_moss_inner_compile_wrapper
    )
    m.model_options[_tc.TORCH_COMPILE_KWARGS] = {
        "backend": compile_kwargs.get("backend"),
        "options": None,
        "mode": compile_kwargs.get("mode"),
        "fullgraph": compile_kwargs.get("fullgraph"),
        "dynamic": compile_kwargs.get("dynamic"),
    }


def _apply_malloc_graph_off_wrapper(m) -> None:
    """Keep the aimdo allocation graph ("Comfy model compiler") off while compiled code runs.

    Measured crash (``user/hswq_torch_compile_crash.log``, MOSS ConvRot INT8, first
    USDU tile)::

        Fatal Python error: Aborted
        Current thread (most recent call first):
          comfy/ldm/moss_image/model.py, line 148 in forward          (Block.forward)
          comfy/ldm/moss_image/model.py, line 269 in torch_dynamo_resume_in__forward_at_260
          comfy/ldm/moss_image/model.py, line 260 in torch_dynamo_resume_in__forward_at_253

    Line 260 is ``comfy.model_prefetch.malloc_graph_begin(device)``; from there every
    block runs inside ``comfy_aimdo.malloc_graph.record``, which records the first
    block's allocations and expects every following ``iterate("block")`` to repeat
    them. dynamo / inductor compile the first ``Block.forward`` inside that region, so
    the allocations seen there are the compiler's, not the block's, and the process
    is aborted natively at the first block.

    ``comfy.model_prefetch.malloc_graph_enabled`` already honours ComfyUI's own
    ``--disable-comfy-compiler`` switch (``args.disable_comfy_compiler``). This wrapper
    sets that switch only for the duration of the compiled model call and restores it
    afterwards, so ``malloc_graph_begin`` / ``prefetch_queue_pop`` take ComfyUI's
    built-in "no allocation graph" path. Uncompiled models and other runs keep the
    allocation graph exactly as configured.
    """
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


_MALLOC_GRAPH_OFF_KEY = "hswq.torch_compile.malloc_graph_off"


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

        # Before first inductor compile: kill spawn ProcessPool (utils shadow).
        _configure_inductor_for_comfy()
        _enable_native_crash_log()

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
        _patch_cast_bias_weight_for_compile()
        _patch_int8_linear_for_compile()
        _patch_linear_input_act_for_compile()
        _patch_prefetch_queue_pop_for_compile()
        _protect_moss_malloc_graph(diffusion_model)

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
                _apply_moss_inner_forward_compile(m, diffusion_model, compile_kwargs)
                logger.info(
                    "[HSWQ TorchCompile] MOSS-Image whole_model: compiling _forward "
                    "(DIFFUSION_MODEL wrappers such as EasyCache stay eager)"
                )
            else:
                set_torch_compile_wrapper(model=m, keys=compile_key_list, **compile_kwargs)
        except Exception as e:
            raise RuntimeError("HSWQ TorchCompile failed") from e

        _apply_malloc_graph_off_wrapper(m)
        logger.info(
            "[HSWQ TorchCompile] aimdo allocation graph is off while the compiled model "
            "runs (args.disable_comfy_compiler scoped to the model call)"
        )

        _log_inductor_state(f"scope={compile_scope}")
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
