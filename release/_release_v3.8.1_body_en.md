<table align="center">
  <tr>
    <td align="center" bgcolor="#3478ca" width="88" height="36"><font color="#ffffff"><b>EN</b></font></td>
    <td align="center" bgcolor="#e5e7eb" width="88" height="36"><a href="https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/blob/main/zhmd/v3.8.1.md"><font color="#4b5563"><b>中文</b></font></a></td>
  </tr>
</table>

## Overview

**Torch.compile on the HSWQ Torch Compile node now runs MOSS-Image ConvRot INT8 packs under inductor without diverging from eager and without aborting the process, and a new `compile_scope` widget selects which modules are compiled.**

Both defects surfaced on the same run: the Moody-Moss-Mix ConvRot INT8 pack compiled whole-model (`inductor`, `max-autotune-no-cudagraphs`) inside a multi-tile USDU run died on the first tile with `Windows fatal exception: code 0x80000003` (`Fatal Python error: Aborted`), the native stack running through `c10::StorageImpl::~StorageImpl` into `c10::cuda::warn_or_error_on_sync` and `c10_cuda_check_implementation`.

**The compiled graph was computing a different function than eager.** dynamo traced into `comfy.ops.linear_input_act` and `comfy_kitchen.int8_linear`. The fused situ + online-rotation INT8 GEMM hands its tensors to the nanobind kernel through `__dlpack__`, which cannot execute on FakeTensors; traced, the path either raised `Cannot access data pointer of Tensor` or silently decomposed into a different computation — measured on the Block 0 `ffn_down` `situ` GEMM, the compiled output diverged from eager with `rel_l2=1.368`. Both entry points are now marked opaque to dynamo with `torch._dynamo.disable`: dynamo stops at the call boundary, the GEMM runs eagerly on real tensors, the surrounding arithmetic stays compiled, and the same measurement reads `rel_l2=0.0`.

**The abort came from compiling inside comfy-aimdo's allocation recording region.** `MOSSImage._forward` wraps its block loop in `malloc_graph_begin` / `malloc_graph_end`, and each block opens a scope through `prefetch_queue_pop`. When the first block is compiled, inductor's own allocations — autotune workspaces, compiled-kernel temporaries — are recorded into the allocation graph; the remaining blocks cannot repeat that pattern, and freeing a tensor allocated under the recording hits the CUDA check and aborts. The node now keeps ComfyUI's allocation graph off for the duration of the compiled model call only: an APPLY_MODEL wrapper flips `args.disable_comfy_compiler` and restores the previous value in `finally`, so the recording region never sees compiler allocations and uncompiled models keep the graph exactly as configured.

A `compile_scope` widget (`per_block` / `whole_model`) now selects which modules torch.compile is applied to. It is appended last in `INPUT_TYPES`, so the widget order of saved workflows is preserved; the legacy `patch_distorch_weight_cast` switch is still accepted but changes nothing.

---

## Features

- **MOSS-Image ConvRot INT8 under torch.compile**: measured on the Moody-Moss-Mix pack (inductor, `max-autotune-no-cudagraphs`, `whole_model`) with a full multi-tile USDU run — compile applies, every tile completes, the native abort is gone.
- **Fused ConvRot accuracy preserved at the compile boundary**: `comfy_kitchen.int8_linear` and `comfy.ops.linear_input_act` run eagerly with real tensors; measured divergence on the fused `situ` GEMM drops from `rel_l2=1.368` to `0.0`.
- **`compile_scope` widget**: `per_block` compiles every transformer block separately, `whole_model` compiles the diffusion model as one graph; appended last so saved workflows keep their widget order.
- **Allocation-graph scoping**: ComfyUI's allocation graph stays off only while the compiled model call runs; uncompiled models and other model families keep it exactly as configured.
- **Bilingual documentation**: README, changelog, and these release notes are kept in English and 中文.

---

## Compatibility

- **Nothing to migrate**: node name, inputs, and saved workflows are unchanged. `compile_scope` defaults to `per_block` and is appended last, so existing `widgets_values` load without the `Value not in list` reordering error.
- **`patch_distorch_weight_cast` is inert**: accepted for saved workflows; `comfy.ops` / `comfy_aimdo` module globals are left exactly as ComfyUI ships them.
- **`cudagraphs` backend still discouraged with USDU**: multi-tile shapes on `cudaMallocAsync` pools hit pool-check errors; the default remains `inductor` + `max-autotune-no-cudagraphs`.
- **Allocation graph during compiled calls**: ComfyUI's "model compiler" recording is skipped only for the compiled model's forward; the behaviour is identical to `--disable-comfy-compiler` scoped to that call.

---

## Links

- **Changelog**: see [`changelog.md`](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/blob/main/changelog.md) (v3.8.1 entry).
- **Chinese release notes**: [`zhmd/v3.8.1.md`](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/blob/main/zhmd/v3.8.1.md).
- **Previous release**: [v3.8.0](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.8.0).
