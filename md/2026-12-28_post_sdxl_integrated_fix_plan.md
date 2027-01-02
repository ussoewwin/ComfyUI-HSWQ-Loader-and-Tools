# HSWQ Loader Post-SDXL Integrated Fix Plan

- Created: 2026-12-28
- Status: **Plan only (not implemented; zero code changes to the target repository)**
- Target repository: `ComfyUI-HSWQ-Loader-and-Tools` (HEAD `d054d61`)
- Target core: ComfyUI `0.50.0` (PyTorch `2.16.0+cu135`)
- Position: Phase 3 of the pre-work that precedes `nunchaku-hswq`. Phase 1 (SD1.5 isolation) is complete. Phase 2 (SDXL ConvRot INT8 global patch separation and removal) is defined in `md/2026-12-27_sdxl_convrot_int8_global_patch_separation_plan.md` and is not implemented yet. This plan is executed **after** Phase 2. No code is changed by this document; every change below waits for the Owner's instruction.

---

## 0. Baseline corrections and verified facts

Verified on 2026-12-28 by reading the source files named below and, where stated, by safetensors-header measurement. No model was run for this plan. Items marked "measured" carry a previous measurement; everything else is source-read.

### 0.1 Corrections to the prior three-step proposal

| # | prior proposal statement | verified fact (source) |
|---|---|---|
| E1 | Qwen `qwen_w4a8_forward.py` L60-75 `set_w4a8_residual_terms`, L123-175 `add_w4a8_lora_residual`; Flux1 L66-67, L135-175 | Qwen `set_w4a8_residual_terms` L60-94 (FP32 conversion L74-75), `add_w4a8_lora_residual` L127-183 (FP32 input L143, final FP32 add L183); Flux1 `set_w4a8_residual_terms` L52-86 (FP32 L66-67), `add_w4a8_lora_residual` L119-175 (FP32 input L135, final L175) |
| E2 | Krea2 `int8_forward.py` L84 and Z-Image `zi_nvfp4_forward.py` L510 have "the same loop" | The loop lines are right, but both compute in the activation dtype, not FP32: Krea2 `_add_krea2_lora_residual` L48-149 (`dt = inp.dtype` L62; factors cast to `(dev, dt)` L65-81; loop L84); Z-Image `add_zi_lora_residual` L471-572 (`dt` L488; cache L491-507; loop L510). The FP32 issue is confined to the two W4A8 files |
| E3 | "concatenate down and up to one low-rank GEMM" (unconditional) | Terms are `(down, up, scale, offset)` with per-term `scale = float(strength) * alpha_scale` with `alpha_scale = float(alpha) / rank` computed per term in `qwen_w4a8_lora_bake.py` / `w4a8_lora_bake.py` L98-101 (the forward files only receive `float(scale)` at Qwen L86 / Flux1 L78) and per-term `offset=(start, length)` (Qwen L66-74; Flux1 L66-74). Concatenation is valid only inside one offset group and only after folding `scale` into one factor |
| E4 | "strength_model != 1.0, non-lora (lokr), function patches are left in patches" | Qwen/Flux1 W4A8 raise `RuntimeError` and abort the load (Qwen `qwen_w4a8_lora_bake.py` L144-155; Flux1 `w4a8_lora_bake.py` L144-155; return-None conditions L62-96 / L62-96). Z-Image and Krea2 fall back to requant bake and delete the patch (Z-Image `nvfp4_lora_bake.py` L316-361; Krea2 `int8_lora_bake.py` L247-283). Leftover patches come only from skip paths (missing module/weight, non-QT, no set_func, out-of-target keys) and the set is unmeasured |
| E5 | "hswq_bake=True forces legacy patcher for LoRA residual hooks" | True that it forces `clone(disable_dynamic=True)` (L151-155), but `hswq_bake` is unused in `load_unet_hswq_weight_dtype` (`patches/comfy_quant_int8.py` L3529 signature, no reference in body); `_hswq_bake_enabled` is unconditionally True (L3609-3611). So the toggle's only effect is the clone of L155 |
| E6 | "clone(disable_dynamic=True) can simply be removed to keep DynamicVRAM" | Removing it alone skips DisTorch2 block placement: `distorch/distorch_2.py` patches only `ModelPatcher.partially_load` (L350), requires `_distorch_v2_meta` (L238-244), and `ModelPatcherDynamic.partially_load` (model_patcher.py L2256-2273) does not call the legacy method. No Dynamic support in distorch_2 (grep 0 hits) |
| E7 | "int8_tensorwise / asym_w4a8_int8 / NVFP4 are all quantize_input: False" | `quant_ops.py` L238-243 (`int8_tensorwise`) and L252-257 (`asym_w4a8_int8`) set `quantize_input: False`; `nvfp4` L222-227 has no such key -> default `True` (`ops.py` L1669). Z-Image ConvRot NVFP4 quantizes the activation once in its own forward (`zi_nvfp4_forward.py` L440) |
| E8 | (new) fused `linear_input_act` would still run the LoRA residual | No: `comfy.ops.linear_input_act` L1200-1229 routes quantized weights to `weight.linear_input_act(...)` (L1118-1127) and bypasses module `forward`, where the residual wrappers live (Qwen L186-197; Flux1 L178-189; Krea2 L152-167; Z-Image L575+) |
| E9 | (found on self-audit 2026-12-28) the previous wording "compute in `inp.dtype` and return `out + total`" | The stock output `out.dtype` is `params.orig_dtype = compute_dtype` (`ops.py` L1501), and `_forward` returns `F.linear(input, weight, bias)` (L1616) where `weight` is cast with `weight.to(dtype=input.dtype)` on the `weight_only_quant` branch (L1647). Returning without a final `.to(out.dtype)` can promote dtype if `total.dtype` differs from `out.dtype`; also the current code rounds after summing in FP32 (L183 / L175) whereas summing in activation dtype rounds differently |
| E10 | (found on self-audit 2026-12-28) "call `add_w4a8_lora_residual` explicitly on the fused output" as an unconditional rule | `comfy.ops.linear_input_act` **falls back to `linear(...)`** (i.e. module `Linear.forward`, which already contains the residual wrapper) when conditions are not met (`ops.py` L1209-1213 and L1226-1228: `in_training`, `comfy_force_forward`, `_full_precision_mm`, non-quantized weight without `_fp16_linear_wanted`, or `NotImplemented` from `_try_quantized_linear_input_act`). An unconditional extra residual add **doubles the LoRA delta** on fallback |
| E11 | (found on self-audit 2026-12-28) H-2(b) leftover causes listed without hybrid INT8-protect keys and without special-family global arming | Qwen and Flux1 W4A8 bake skip any key whose `module.quant_format != "asym_w4a8_int8"` with `skipped += 1` and **leave it in `patches`** (Qwen L141-143, Flux1 L141-143): on hybrid packs this includes the `int8_tensorwise` protect layers (246 on Qwen per header measurement). Also, special-hybrid loaders themselves arm the shared global INT8 stack: Qwen W4A8 `qwen_w4a8_load_unet.py` L62-73 (`apply_comfy_quant_int8_patches()` at L70), Flux1 W4A8 `flux1_w4a8_load_unet.py` L59-66 (at L64), Z-Image `zimage_convrot_nvfp4/load_unet.py` L128 (imports it; its NVFP4 arm at L135). Phase 2 removing `apply_comfy_quant_int8_patches()` from the SDXL branch does not stop special families from re-arming it on their next load |

### 0.2 Verified facts used by the plan

1. W4A8 residual implementation (Qwen and Flux1 identical in structure):
   - `set_w4a8_residual_terms(module, terms, key)` (Qwen L60-94; Flux1 L52-86): each `(down, up, scale, offset)`; at registration `down`/`up` are converted to `torch.float32` (Qwen L74-75; Flux1 L66-67).
   - `add_w4a8_lora_residual(module, inp, out)` (Qwen L127-183; Flux1 L119-175): `x_f = inp.to(dtype=torch.float32)` (Qwen L143; Flux1 L135); per term `F.linear(F.linear(x_f, down), up) * scale` (Qwen L148; Flux1 L140); offset terms allocate `torch.zeros((*delta.shape[:-1], out.shape[-1]))` and assign the slice (Qwen L157-163; Flux1 L149-155); return `(out.to(dtype=torch.float32) + total).to(dtype=out.dtype)` (Qwen L183; Flux1 L175).
   - Invoked from the wrapped `Linear.forward` (Qwen L191-197; Flux1 L183-189) and, for Flux1, from the parity forward (`flux1/w4a8_comfy_parity.py` L611-614, `add_w4a8_lora_residual(self, raw, ...)`).
2. Dynamic patcher selection and override points (ComfyUI 0.50.0):
   - comfy-aimdo enabled -> `main.py` L322-324 `CoreModelPatcher = ModelPatcherDynamic`, `aimdo_enabled = True`.
   - `comfy/sd.py` L2489 `ModelPatcher = comfy.model_patcher.ModelPatcher if disable_dynamic else comfy.model_patcher.CoreModelPatcher`.
   - `model_patcher.py` L433-443 `clone(disable_dynamic=True)` sets `class_ = ModelPatcher` for a dynamic patcher.
   - `ModelPatcherDynamic.load` L1938-2145: `setup_param` L2026-2044 (shape mismatch -> `return (True, 0)` L2036-2037; otherwise `LowVramPatch` attach L2038-2040); small modules (`module_mem <= 16 * 1024`, L2075/2082) are forced; `force_load_param` L2055-2065 (`force_load=True` for small modules at L2083) (`patch_weight_to_device(..., force_cast=True)`); logs `Module ... has resizing Lora - force loading` L2081, `... patches attached` L2136.
   - `ModelPatcherDynamic.partially_load` L2256-2273 overrides without super call.
3. Existing bake conditions:
   - W4A8: `_extract_w4a8_lora_terms` Qwen L49-102 / Flux1 L49-102; raise on non-plain factors in `bake_w4a8_patches_on_patcher` Qwen L121-172 / Flux1 L121-172 (L144-155); hooks installed on `ModelPatcherDynamic.load` and `mm.load_models_gpu` (Qwen L196-266; Flux1 L196-266).
   - Z-Image: `_extract_zi_lora_residual` L155-275; `_bake_keys_on_module` L316-361; `bake_nvfp4_convrot_patches_on_dynamic_patcher` L380-474; requant fallback L345-349; patch deletion L355-358; skip paths L442-453.
   - Krea2: `_extract_lora_residual` L126-244; `_bake_residual_keys_on_module` L247-283; `bake_remaining_quant_patches_on_dynamic_patcher` L302-399; skip paths L350-362; legacy partially_load hook L727-811.
   - SDXL INT8: `_bake_int8_patches_on_dynamic_patcher` `patches/comfy_quant_int8.py` L1479-1575; only `QuantizedTensor` with `set_func` is baked (L1538-1545), rest continues (remains in patches).
4. Core fusion API (H-3):
   - `comfy.ops.linear_input_act` L1200-1229; `_try_quantized_linear_input_act` L1118-1127; `INPUT_ACT_EAGER` L1079-1083 (`gelu_tanh`, `swiglu`, `situ`); `rms_norm` handled at L1087-1104. `residual`/`residual_scale` are applied by `_linear_residual` L1107-1108.
   - `TensorWiseINT8Layout.linear_input_act` (`comfy_kitchen/tensor/int8.py` L321-332, passes `convrot`), `AsymW4A8Int8Layout.linear_input_act` (`tensor/w4a8_int8.py` L375-388).
   - Current callers in core: `ldm/moss_image/model.py` L156, `ldm/wan/model.py` L199, `ldm/qwen_image21/model.py` L55, `ldm/flux3/model.py` L72, `ldm/lightricks/model.py` L331, `ldm/minimax/model.py` L222, `ldm/minimax/vae.py` L294-295, L313, L319, L373, L539, `ldm/minimax_music/ar.py` L98, `ldm/fibo2/model.py` L65, `ldm/sensenova/model.py` L182, `ldm/wan/model_vsr.py` L232.
   - No callers in `ldm/qwen_image/model.py` (GELU L16-25, FeedForward L28-52), `ldm/krea2/model.py` (SwiGLU L51-62, block use L139-143), `ldm/lumina/model.py` (Z-Image path; FeedForward L188-242), `ldm/flux` (Flux1).

### 0.3 Measured pack facts from the Phase-2 baseline (header measurement, 2026-12-27)

- Qwen Image hybrid W4A8: 846 quantized 2D layers = 246 `int8_tensorwise` + 600 `asym_w4a8_int8`; 0 4D; 0 CLIP.
- Flux1 W4A8: 314 = 144 `int8_tensorwise` + 170 `asym_w4a8_int8`.
- Z-Image hybrid NVFP4: 208 = 109 `int8_tensorwise` + 99 `nvfp4`.
- Krea2 INT8: 224; MOSS INT8: 153.

---

## 1. Goal and Scope

### Goal
Three work items, in the safety order of the prior proposal:
1. **H-1 (first)**: W4A8 LoRA residual (Qwen Image W4A8, Flux1 W4A8) - remove FP32 residual compute and the per-term GEMM loop.
2. **H-2 (second)**: DynamicVRAM path - (a) `HSWQUNetLoaderDisTorch2` default forcing legacy patcher; (b) leftover patches / force-load measurement and absorption.
3. **H-3 (third, last)**: block fusion gap - use `comfy.ops.linear_input_act` in blocks that do not use it (Qwen Image old; Z-Image/Lumina; Krea2), one family at a time.

### Out of scope
- Phase 2 SDXL separation plan and SD1.5 isolation.
- Quantization format/kernel math in ComfyUI core / comfy_kitchen.
- Any edit of ComfyUI core files (runtime, per-instance or per-family patches only, as the repo does today).
- Non-INT8 / non-hybrid families.

---

## 2. Target Design

### H-1: W4A8 LoRA residual - activation dtype, concatenated low-rank GEMM, slice add

Files: only `nodes/qwen image convrot w4a8/qwen_w4a8_forward.py` and `nodes/flux1 convrot w4a8/flux1_w4a8_forward.py`.

1. Registration (`set_w4a8_residual_terms`, Qwen L60-94 / Flux1 L52-86): keep `down` / `up` in their given dtype (`down.detach().contiguous()`, `up.detach().contiguous()`), drop the `.to(dtype=torch.float32)` (Qwen L74-75 / Flux1 L66-67). All shape/type validation stays as is.
2. Per-module cache keyed on `(device, dtype)` for the activation-dtype copies (same pattern as Krea2 `int8_forward.py` L65-81 and Z-Image `zi_nvfp4_forward.py` L491-507). Invalidate on `set_w4a8_residual_terms` and `clear_w4a8_residuals` (Qwen L101-116 / Flux1 L93-108).
3. `add_w4a8_lora_residual` (Qwen L127-183 / Flux1 L119-175):
   - compute in `out.dtype` (use `dt = out.dtype`, and `x = inp.to(dtype=dt)` only if `inp.dtype != dt` so the return is guaranteed to be `out.dtype` — no FP32 promotion on return; see E9. Whether `inp.dtype == out.dtype` holds on every path stays a Phase 0 check);
   - group terms by `offset` (the `None` group first; each distinct `(start, length)` is its own group);
   - inside a group, fold that term's `scale` into `down` (or `up`; choose by a measured check) and concatenate: `down_cat` along dim 0 (rank axis), `up_cat` along dim 1;
   - one `F.linear(F.linear(x, down_cat), up_cat)` per group (two GEMM calls per group instead of two per term);
   - for offset groups, accumulate into `out[..., start:start+length]` directly on a fresh `out` (no full-width `torch.zeros` allocation);
   - accumulate into `out` (or `out + total`) in `out.dtype` and guarantee the return dtype is `out.dtype` (note: adding in `out.dtype` vs the current FP32 sum rounds slightly differently, which Gate A's 25-seed gate measures).
4. Keep counters/evidence lines (`_RESIDUAL_HITS`, `_RESIDUAL_LAYERS`, `_COUNTERS`, `log_w4a8_lora_bake_evidence`) semantics unchanged (Qwen L171-182 / Flux1 L163-174).
5. H-1 does not touch Krea2/Z-Image loops (they already use the activation dtype; their loops also include `lokr` terms and remain separate).

Phase 0 checks (before any edit):
- Read-only: confirm the input dtype equals the stock output dtype in both the wrapped-forward path and the Flux1 parity path (`flux1/w4a8_comfy_parity.py` L611-614).
- Unmeasured: count of terms per module, offset presence and scale distribution on a real LoRA run (requires a measured run under the Owner's instruction).
- Decide `scale` placement (`down` vs `up`) by BF16 rounding check.

### H-2: DynamicVRAM

#### H-2(a): `HSWQUNetLoaderDisTorch2` legacy patcher default
Locus: `nodes/hswq_unet_distorch2.py` L145-163 (`hswq_bake` default True, L131-142).

Verified current behavior: `hswq_bake=True` -> `patcher.clone(disable_dynamic=True)` when `patcher.is_dynamic()`; on a comfy-aimdo machine the core default patcher is `ModelPatcherDynamic` (`main.py` L322-324, `sd.py` L2489). `hswq_bake` has no other effect today (0.1 E5).

Constraint (0.1 E6): `clone(disable_dynamic=True)` exists because DisTorch2's block placement lives in `new_partially_load`, installed on the legacy `ModelPatcher.partially_load` (distorch_2 L350); in the Dynamic class its `partially_load` (model_patcher.py L2256-2273) is never the patched one. Also `new_partially_load` itself falls back when `_distorch_v2_meta` is absent (L238-244).

Plan (decision after Phase 0 measurement, not assumed):
1. With `hswq_bake=False` (Dynamic) on a pack via this node, measure: does the load succeed, is the patcher `ModelPatcherDynamic` (`prepared for dynamic VRAM loading`), is DisTorch block placement skipped, do the family bake hooks still run (Z-Image/Krea2/W4A8 hooks wrap `ModelPatcherDynamic.load`).
2. Options to evaluate in Phase 0:
   - (a) Add a Dynamic-compatible placement path (wrap/integrate at `ModelPatcherDynamic.load` or an equivalent scoped path; `distorch/distorch_2.py` currently has none);
   - (b) If placement is impossible without legacy, keep the clone but expose it as an explicit measured decision (no silent default), and state which model families/use cases need DisTorch placement.
3. Only after 1-2: change the default so DynamicVRAM is not forced off for loads where it is not needed.

#### H-2(b): Leftover patches after bake
- The prior claim (0.1 E4) about `strength_model != 1.0 / lokr / function` being left in patches is wrong for the current bake code. The real leftover set = skip paths in the family bake: module lookup failure / `weight is None`, non-QT weight, `set_func is None`, out-of-target keys (`skipped_not_convrot`, `skipped_not_nvfp4`, W4A8 `skipped`), and for SDXL INT8 all keys that are not `QuantizedTensor` with `set_func` (`patches/comfy_quant_int8.py` L1538-1545).
- Phase 0 measurement (Owner-permitted method; ComfyUI MCP only): count the core log lines `Module ... has resizing Lora - force loading` (model_patcher.py L2081) and `... patches attached` (L2136) per family; list/classify leftover keys (not measured yet).
- Then, per class:
  - LoRA on a QuantizedTensor skipped only because `strength_model != 1.0`: note ComfyUI applies `weight *= strength_model` before the adapter (`comfy/lora.py` L498-516). A linear formulation exists in principle (`out = strength_model * stock_out + delta`), but it changes the residual contract and must be validated per adapter type - treat as an option, not a decision.
  - Non-QT (float) weights: stock LoRA path is correct; do not touch.
  - Hybrid `int8_tensorwise` protect keys skipped by the W4A8 pass (E11): they stay in `patches` after the W4A8 pre-load bake and enter `ModelPatcherDynamic.load`. Note the hook order: the W4A8 bake wraps `ModelPatcherDynamic.load` to run **before** the underlying load (Qwen `qwen_w4a8_lora_bake.py` L220-228), while `_patch_model_patcher_dynamic_int8_lora_bake` (`patches/comfy_quant_int8.py` L1601-1628) runs `true_orig` **first** and then bakes. Which one ends up outermost depends on global arm order, which is unmeasured.
  - Special-family global re-arm after Phase 2 (E11): Qwen W4A8 and Flux1 W4A8 call `apply_comfy_quant_int8_patches()` from `patches/comfy_quant_int8.py` on every load (with the arm-order constraint documented at `qwen_w4a8_load_unet.py` L88-93: INT8 stack first, W4A8 wrap second, because the W4A8 `mixed_precision_ops` wrapper mirrors the INT8 markers and must sit on top). Z-Image also imports it (`load_unet.py` L128; its NVFP4 stack is `apply_comfy_quant_nvfp4_patches`). Krea2 uses its own `nodes/krea2_convrot_int8/comfy_quant_int8_krea2.py` L126 `apply_comfy_quant_int8_patches` (installed by `load_unet_hswq_weight_dtype` at `patches/comfy_quant_int8.py` L3564-3583). Consequence: after Phase 2 cleans SDXL, loading Qwen/Flux1/Z-Image/Krea2 still mutates global `ops` state. In Gate D (other families), verify both orders: "SDXL -> special hybrid" (does SDXL's separation get undone by globals installed by the special family? Test in a separate process or measure global identity before/after) and "special hybrid -> SDXL". This is reported as measured fact, and scope for changing special-family arming is a separate decision (requires the Owner's instruction; it is not silently bundled into H-1/H-2 edits).
  - Any other leftover: report measured; do not hide.

### H-3: Block fusion gap (`comfy.ops.linear_input_act`)

Facts: see 0.2 item 4 and 0.1 E8.

- **Qwen Image (old)** (`comfy/ldm/qwen_image/model.py`): `GELU` L16-25 (Linear -> `F.gelu(approximate="tanh")`), `FeedForward` L28-52 (GELU module, Dropout, Linear -> `net[2](net[0](x))` L49-52). Candidate: `comfy.ops.linear_input_act(self.net[2], self.net[0](x), "gelu_tanh")` (the WAN form, `ldm/wan/model.py` L199). Verified: `qwen_image` is the model for Qwen Image (not `qwen_image21`, which already uses the fused call at L55).
- **Z-Image** (`ldm/lumina/model.py` FeedForward L188-242): `w2(clamp_fp16(silu(w1(x)) * w3(x)))` L241-242 with two separate projections and `clamp_fp16`. The fused `swiglu` input_act expects a single pre-activation tensor whose halves are gate and up (like `qwen_image21` `gate_up` L44-55). Not a drop-in; must be evaluated separately (and the `clamp_fp16` semantics must be preserved).
- **Krea2** (`ldm/krea2/model.py` `SwiGLU` L51-62: separate `gate` L57 / `up` L58 / `down` L59; block use L139-143): same two-projection issue; not a drop-in.
- **Mandatory precondition 1 — no double residual (E10)**: `linear_input_act` falls back to `linear(...)` (module `forward`, which already applies the residual wrapper) when conditions are not met (`ops.py` L1209-1213, L1226-1228). Therefore the fused path must never unconditionally add the residual on top of `linear_input_act`. The safe rule: fuse **only** when the layer is in the fusion-eligible state and no residual wrapper will run twice — concretely, decide the branch on the module's own inputs: if the fused path is taken, call `linear_input_act` for the GEMM+act and apply the module's residual explicitly **once**; otherwise call the stock `self.net[2](...)` so the existing wrapper handles the residual once. Before coding, verify for each candidate that `_try_quantized_linear_input_act` cannot return `NotImplemented` after we chose the fused branch (if it can, choose the stock branch up front using the exact conditions of `ops.py` L1206-1211 — `QuantizedTensor` weight, `_full_precision_mm` False, `comfy_force_forward` False, not `in_training`, cast hooks state — and handle any residual inside that branch without a second pass). Verify by `residual_hits` count matching 1x on both fused and non-fused runs.
- **Mandatory precondition 2 — Qwen Image `Dropout`**: `QwenImage` old `FeedForward` contains `nn.Dropout(dropout)` at `self.net[1]` (L46, default `dropout=0.0` at L34). Replacing the loop `for module in self.net:` with `net[2](net[0](x))` skips `net[1]`; that is exact only when `dropout.p == 0.0` or `not self.net[1].training` (identity). Also keep `self.net[0](x)` as a real module call so the `GELU` Linear's own LoRA patches/residuals (if any) still execute. Only take the fused path when `self.training` is False (inference) and `self.net[1].p == 0` (or training disabled).
- **Patch mechanism (to decide in Phase 0)**: an instance-scoped override of the FFN module `forward` on modules of the loaded model (walk `named_modules()`), not a class-level monkey patch. `transformer_options["patches_replace"]["dit"]` replaces whole blocks (too large a surface). Do not touch core files.
- Order: H-3 last, per family; Qwen Image first candidate only after H-1 and H-2 gates pass.

---

## 3. Verification Plan (Gates)

### Gate A - H-1 (per family: Qwen Image W4A8, Flux1 W4A8)
- 25-seed trajectory gate (per-step latent cosine): PASS = mean final cosine >= 0.95 AND 0/25 bifurcated. Report before/after values.
- Direct visual check of the VAE-decoded final image (no PSNR/MSE/dB; no success-status-only conclusion).
- Residual `EVIDENCE` counts (`terms_set`, `residual_layers`, `residual_hits`) equal to before.
- Wall time (`Prompt executed in ...`) before/after with the same seed/steps/resolution; report measured numbers only.
- Diff confined to the two W4A8 forward files.

### Gate B - H-2
- After the H-2(a) change: `ModelPatcherDynamic` is the loaded patcher (log), DisTorch placement still occurs or is declared inapplicable with the measured log; no silent skip.
- H-2(b): leftover key counts from core logs before/after, classified list; any newly absorbed case passes the family gate.
- 25-seed gate + visual check remain PASS; VRAM numbers as measured (MCP stats/log).

### Gate C - H-3
- Per family: 25-seed gate before/after, visual check, residual `EVIDENCE` hits match the expected count.
- Evidence that the fused path runs (a permanent EVIDENCE-style log line, not a temporary probe).

### Gate D - Other families unaffected
- Per step the diff touches only the target family files; SD1.5, SDXL (after Phase 2), Z-Image, Krea2, MOSS, Flux1, Qwen stay unchanged except the planned step.

### Gate E - Hygiene
- English-only repo docs, no machine absolute paths, LF only, no leftover temporary files, no unrequested changes.

---

## 4. Implementation Order
- Phase 0 (read-only; measurements require the Owner's permission): complete the H-1 / H-2(a) / H-2(b) / H-3 checks above.
- Phase 1: H-1 (Qwen + Flux1 W4A8 forward files). Gates A, D, E.
- Phase 2: H-2(a), H-2(b). Gates B, D, E.
- Phase 3: H-3, family by family (Qwen Image first). Gates C, D, E.
- Each phase: live sync by file copy only; commit/push only on the Owner's explicit instruction.

## 5. Rollback and Commit Policy
- Back up the pre-edit files outside the repo; SHA-256 verified rollback.
- Live sync = file copy only, never moving the live git refs; no push without instruction; no changelog/release notes unless instructed.

## 6. Open Items (Explicitly Unmeasured)
- Terms per module, offset presence, scale values in the real W4A8 LoRA runs.
- `inp.dtype == out.dtype` on every W4A8 path (stock + Flux1 parity); code now targets `out.dtype` directly.
- Leftover patches / force-loaded keys per family after bake (core log counts), including hybrid `int8_tensorwise` protect keys skipped by the W4A8 pass (E11).
- Global `ops` state identity after loading special hybrids following Phase-2 SDXL separation (E11: special families re-arm `apply_comfy_quant_int8_patches` themselves).
- Whether `hswq_bake=False` (Dynamic) works at all for DisTorch2 placement today.
- Whether a Dynamic-compatible DisTorch placement is feasible.
- Speed delta of H-1 and H-3.
- Z-Image / Krea2 fusion feasibility (`clamp_fp16`, separate gate/up projections).
- Which `ModelPatcherDynamic.load` wrapper ends up outermost between the W4A8 pre-load bake and the INT8 post-load bake (depends on runtime arm order).

---

## 7. The final target state (after H-1 / H-2 / H-3) and the road to it (`nunchaku-hswq`)

Added per the Owner's instruction to append the final target state and its flow to this plan, verifying correctness against the code first. Every mechanism described below was checked against the source on 2026-12-28: the Nunchaku fork source `nunchaku-unofficial` (HEAD `55b13a0`; the installed package in ComfyUI's `python_embeded` is `nunchaku` `1.3.1.post1`), plugin `ComfyUI-nunchaku` (`custom_nodes/ComfyUI-nunchaku`), HSWQ Loader at HEAD `c4b2d75` (plan commit) and ComfyUI 0.50.0 / comfy_kitchen sources. Statements that differ from the earlier pasted analysis are marked **CORRECTED** with the exact code lines. Nothing in this section has been implemented.

### 7.1 Where this plan sits in the whole flow

The overall flow is linear and phases are not interleaved:

1. **Phase 1 (done)**: SD1.5 ConvRot INT8 isolation from global monkey-patching (`c86f5c5`..`9b46f7a`).
2. **Phase 2 (planned, not implemented)**: SDXL ConvRot INT8 global patch separation (`md/2026-12-27_sdxl_convrot_int8_global_patch_separation_plan.md`) — leave plain ConvRot INT8 to ComfyUI core, keep only the true special cases (embedded CLIP plumbing + 4D Conv2d), delete SDXL's global wrappers.
3. **Phase 3 (this document, H-1 → H-2 → H-3, in that order)**:
   - **H-1**: W4A8 LoRA residual in activation/output dtype (`out.dtype`) with offset-grouped concatenated low-rank GEMM and slice add (Qwen W4A8 and Flux1 W4A8 forward files).
   - **H-2**: DynamicVRAM path — (a) `HSWQUNetLoaderDisTorch2` default legacy-patcher forcing (resolved together with DisTorch placement feasibility, **E6**); (b) leftover-patch measurement and absorption (including hybrid `int8_tensorwise` protect keys skipped by the W4A8 pass, **E11**).
   - **H-3**: block fusion via `comfy.ops.linear_input_act` for blocks that do not already use it, family by family, with the no-double-residual rule (**E10**) and Qwen `Dropout` guard (**E10 item 2**).
4. **Phase 4 — `nunchaku-hswq` engine package (final ideal form)**: an independent Python package `nunchaku-hswq` (import name `nunchaku_hswq`) that HSWQ Loader calls. Quantization stays HSWQ's (`int8_tensorwise` ConvRot, `asym_w4a8_int8` W4A8, `nvfp4` / ConvRot NVFP4); Nunchaku contributes only the **quantization-independent** runtime techniques (non-SVDQ). Quality is judged by the 25-seed trajectory gate and direct visual check of the VAE-decoded image (never PSNR/MSE/dB). **No FBCache or TeaCache** (they skip compute on small deltas and change results, conflicting with the 25-seed trajectory gate).

Relationship between Phase 3 and Phase 4 (important):
- H-1 is a prerequisite for Phase 4's LoRA handling (it fixes the FP32 residual and per-term GEMM loop on W4A8; H-1's concatenation constraints by `offset` group and folded `scale` carry over directly to the engine).
- H-2 addresses ComfyUI's built-in DynamicVRAM / aimdo path and DisTorch placement. The `nunchaku_hswq` block-offload engine is a **separate, explicit runtime** from ComfyUI's DynamicVRAM VBAR/aimdo loading, so they must not be silently stacked on the same model instance (see 7.4 isolation rule).
- H-3 uses ComfyUI's existing `comfy_kitchen` fusion (`linear_input_act`); Phase 4's `linear.py` (see below) is where per-format forward and fusion live for the engine's quantized modules. Keeping H-3's fusion knowledge in Phase 4 avoids doing fusion twice by two different wrappers.

### 7.2 Verification of Nunchaku's five quantization-independent mechanisms (with corrections)

1. **Block-level asynchronous CPU offload (Ping-Pong) — partially specific, with concrete constraints**
   - Verified: `nunchaku/models/utils.py` `CPUOffloadManager` (L52-262). `__init__` L94-122: `num_blocks_on_gpu` default 1, `use_pin_memory` default True, `on_gpu_modules` list, `buffer_blocks = [copy.deepcopy(blocks[0]), copy.deepcopy(blocks[0])]` (L115 — two buffer blocks deep-copied from block 0). `set_device` L124-161: moves `buffer_blocks` and `on_gpu_modules` to the device, keeps `blocks[:num_blocks_on_gpu]` on GPU, moves the rest to CPU and pins them.
   - Ping-Pong logic in `step` L188-221 and `get_block` L223-243: `buffer_blocks[block_idx % 2]` (L186, L243) -> two buffer slots alternate with block index parity; `compute_stream` vs `memory_stream` (L200-216), events `compute_done` / `memory_done` (L207-212). `step` preloads `current_block_idx + 1` (L209) — and **preloading for the next iteration is triggered from inside the block loop**.
   - **CORRECTED — the class itself is generic (it takes a block list), but it cannot be activated by wrapping the model; the model's own forward loop must call `get_block` / `step`** (in nunchaku it is wired only into the Qwen Image transformer):
     - `CPUOffloadManager` is used in the nunchaku source by `NunchakuQwenImageTransformer2DModel` (`models/transformers/transformer_qwenimage.py` L433-469, L556-599; `self.offload_manager` is None elsewhere). Grep over `nunchaku/` finds `offload_manager` only in `transformer_qwenimage.py`.
     - It requires the model's own forward loop to do all four steps: `initialize(compute_stream)` before the loop (L558), `block = self.offload_manager.get_block(block_idx)` (L562), forward that buffer block (L574), and `step(compute_stream)` after each block (L591), plus periodic `torch.cuda.empty_cache()` handling (L599, `empty_cache_freq` default 0). Simply wrapping a model in a `ModelPatcher` subclass cannot redirect `self.transformer_blocks` accesses to buffer blocks without hooking or replacing the forward loop (either per-instance forward wrapper or block-executor integration, decided per model family and completely separated per family).
     - Deep-copy of block 0 (`copy.deepcopy(blocks[0])` L115) duplicates Python/module state (including any attached LoRA wrappers, hooks, or custom attributes) and requires the `deepcopy` of the module structure to succeed. Also `copy_params_into` (`nunchaku/utils.py` L336-387) copies parameters and buffers and handles special keys (`wtscale` etc.) by name convention.

2. **Shielding ComfyUI `ModelPatcher` interference — verified, with exact scope**
   - Verified: `ComfyUI-nunchaku/model_patcher/common.py` `NunchakuModelPatcher` overrides **only `load` and `detach`** (L13-41): `load` calls `self.model.diffusion_model.to_safely(device_to)` inside `with self.use_ejected():` and ignores `lowvram_model_memory` / `force_patch_weights` / `full_load`; it does not call `super().load()`.
   - `to_safely` (`ComfyUI-nunchaku/mixins/model.py` L37-96): raises `ValueError` on any `dtype` argument (L87-91); if `self.offload` is True and a `device` argument is given, returns `self` without moving (L92-95); otherwise calls `self.to(*args, **kwargs)` (L96). Separately, `nunchaku/models/transformers/transformer_qwenimage.py` also overrides `nn.Module.to` (L606+).
   - **CORRECTED — scope limits of `NunchakuModelPatcher` for ComfyUI 0.50.0**:
     - Legacy `ModelPatcher.unpatch_model` calls `self.model.to(device_to)` (`comfy/model_patcher.py` L1185); `NunchakuModelPatcher` itself does not override `unpatch_model` (base `common.py` only) — `zimage.py` overrides `unpatch_model` (L121-140) for `svdq_backup` LoRA restoration. A robust `HSWQModelPatcher` must account for `patch_model`, `unpatch_model`, `load`, `partially_load` and `detach`, not just `load`/`detach`.
     - Under ComfyUI 0.50.0 with comfy-aimdo enabled, `CoreModelPatcher` is `ModelPatcherDynamic` (`main.py` L322-324). Subclassing legacy `ModelPatcher` directly (`class HSWQModelPatcher(ModelPatcher)`) keeps `is_dynamic()` False and opts the model out of aimdo's DynamicVRAM VBAR/HostBuffer management. That is compatible with owning an explicit engine-side block offload manager, **provided** `load_models_gpu` management (partially_load / offload eviction / `ModelPatcher` bookkeeping) still works for an external offload manager. This interplay must be verified in Phase 0/Phase 4 before writing `patcher.py`.

3. **LoRA not baked into quantized weights (low-rank branch) — principle true, mechanism CORRECTED**
   - Verified principle: quantized codes (`qweight` in Nunchaku; `QuantizedTensor._qdata` in HSWQ) are left untouched, so no re-quantization happens on LoRA changes.
   - **CORRECTED — the mechanism is not "concat via a function named `concat_lora_weights` into a residual"**:
     - Grep over `nunchaku/` finds no function named `concat_lora_weights`.
     - In SVDQ layers (`nunchaku/models/linear.py` L122, L227, L274), LoRA lives in dedicated low-rank matrices `proj_down` and `proj_up` that participate in the W4A4 kernel. ComfyUI-nunchaku applies/updates LoRA by replacing `linear.proj_down` and `linear.proj_up` references and keeping backups in `self.svdq_backup` (`model_patcher/zimage.py` L131-145; `transformer_flux.py` L824-827 `block.m.loadDict(state_dict, True)`).
     - Non-quantized part LoRA on Flux is applied as `diff = strength * (lora_b @ lora_a); new_state_dict[k] = v + diff` when updating unquantized weights (`transformer_flux.py` L772-776).
     - Multiple LoRAs are merged offline by concatenating along rank dims in `nunchaku/lora/flux/compose.py` (L193-200) and `nunchaku/lora/flux/nunchaku_converter.py` (L277-312).
   - Consequence for `nunchaku_hswq`: HSWQ `int8_tensorwise` / `asym_w4a8_int8` / `nvfp4` layers do **not** have SVDQ's `proj_down`/`proj_up` kernel hooks (SVDQ-specific; HSWQ's ConvRot rotation + INT8/W4A8 GEMM does not consume SVDQ `proj_down`/`proj_up`). Therefore the non-SVDQ idea that transfers to HSWQ is **"do not bake LoRA into the quantized weight; keep factorised `(down, up, scale)` outside the parameter tensors and add the low-rank result to the layer output"** — which is HSWQ's existing residual approach (W4A8 `add_w4a8_lora_residual`, Krea2 `_add_krea2_lora_residual`, Z-Image `add_zi_lora_residual`), improved by H-1 (concatenation per offset group with folded `scale`, activation dtype). Keeping that table keyed by (block index, layer name) outside module parameters — so copying weights into buffer blocks never overwrites or shifts LoRA — is a sound design decision for our engine (not a verbatim Nunchaku mechanism).

4. **Kernel fusion — real for SVDQ, must not be conflated with HSWQ's available fusions**
   - Verified `nunchaku/ops/fused.py`:
     - `svdq_quantize_w4a4_act_fuse_lora_cuda` (`nunchaku/ops/quantize.py` L11, called in `nunchaku/models/linear.py` L227) fuses input quantization with LoRA `down` projection for SVDQ's W4A4 format. It is a **SVDQ-specific 4-bit kernel** and is not a `comfy_kitchen` function for INT8/W4A8.
     - `fused_gelu_mlp` (`ops/fused.py` L15-80) and `fused_qkv_norm_rottary` (L83+) type-annotate and call **`SVDQW4A4Linear`** (`fc1.quantize`, `svdq_gemm_w4a4_cuda`, `fc2.forward_quant`). They cannot be called with HSWQ `QuantizedTensor` `Linear` modules.
   - Consequence for `nunchaku_hswq/linear.py`: the fusion backend for HSWQ formats is **`comfy_kitchen` via `comfy.ops.linear_input_act` and `ck.int8_linear` / W4A8 kernels**, already investigated in H-3 and already implemented by core. SVDQ's specific fused GELU-MLP/QKV-norm-RoPE CUDA kernels are not reusable with HSWQ quantized tensors. H-3 is therefore the directly transferable fusion work; the `nunchaku_hswq` `linear.py` reuses the same `comfy_kitchen` kernels without Nunchaku's SVDQ dependency.

5. **Text encoder on GPU only during encode — principle verified, exact code detail noted**
   - Verified `ComfyUI-nunchaku/nodes/models/text_encoder.py` `nunchaku_t5_forward` (L116-202): when `get_device([input_ids, attention_mask, embeds]) != "cuda"` (L181), it moves `input_ids` / `embeds` and `self.encoder` to `torch.cuda.current_device()` (L187-190), runs `self.encoder(...)`, converts `hidden_states` to `dtype`, moves `hidden_states` and `self.encoder` back to `original_device` (L195-197), then `gc.collect()` and `torch.cuda.empty_cache()` (L199-200). Otherwise the encoder is not moved.
   - For HSWQ Loader's `nunchaku_hswq`, applying this to an HSWQ-quantized CLIP must use `.to(device)` (device-only, never a dtype cast on `QuantizedTensor`) and must respect ComfyUI's own text-encoder device management (`sd.py` L503 `use_quantized_matmul` context, `load_models_gpu` for CLIP) — duplicating CLIP placement against `ModelPatcher` can cause double GPU memory residency. Phase 0 must check whether ComfyUI 0.50's native CLIP device handling already covers the target family before adding a separate T5/CLIP mover.

### 7.3 Verification of the prior "problems in HSWQ Loader" claims

1. **Claim ① "Double quantization: core quantizes activation, then `_safe_handle_int8_linear_tensorwise` dequantizes it" — mostly incorrect as stated; what IS true is narrower**
   - Core `MixedPrecisionOps.Linear` (`comfy/ops.py` L1669, L1689-1701) quantizes input into `QuantizedTensor` **only when `quantize_input` is True**. For `int8_tensorwise`, `comfy/quant_ops.py` L242 sets `quantize_input: False`, so on the core Linear path `input` is a plain BF16/FP16 tensor, not a `QuantizedTensor`.
   - `_safe_handle_int8_linear_tensorwise` in `patches/comfy_quant_int8.py` (L2361-2403) does contain `if isinstance(input_tensor, QuantizedTensor): input_tensor = input_tensor.dequantize()` (L2373-2374), **but the original comfy_kitchen `_handle_int8_linear_tensorwise` (`comfy_kitchen/tensor/int8.py` L409-410) contains the exact same `dequantize()`**. It also omits `weight_tiled=params.tiled` (present in stock `int8.py` L423) and replaces `params.scale` with `weight_scale` from `get_plain_tensors` (equivalent). The 7 positional args passed at L2391-2399 are in the same order as stock (`int8.py` L415-424); the only call difference is the omitted `weight_tiled` keyword (stock passes it at L423).
   - What actually **drops `input_act` / `residual` or swallows exceptions into float fallback** is a different function, `_safe_cuda_int8_linear` (`patches/comfy_quant_int8.py` L2247-2322), which wraps `ck_cuda.int8_linear`:
     - It forwards `input_act` / `input_act_weight` / `input_act_eps` / `residual` / `residual_scale` **only if present in `_orig_param_names`** (L2305-2316) — on current comfy_kitchen where `int8_linear` accepts them (`comfy_kitchen/__init__.py` L1188-1201), they are forwarded.
     - On exception (L2320-2322) it falls back to `_dequantized_linear()` (L2268-2290), which materializes `w_float = weight.to(device, dtype=torch.float32) * ws` (a temporary FP32 weight tensor, L2270) and runs `try: _apply_act ... except Exception: pass` (L2277-2281) and `try: _apply_residual ... except Exception: pass` (L2286-2289). If `_apply_act` or `_apply_residual` is missing or raises, the activation or residual is **silently omitted**.
     - Also `_safe_handle_int8_mm_tensorwise` / `_safe_handle_int8_addmm_tensorwise` (L2405+) and layout-dispatch table registration (L2571-2574) are installed globally by `_patch_comfy_kitchen_int8_gemm_fallback` (`patches/comfy_quant_int8.py` L2226+), which is called at import and by `apply_comfy_quant_int8_patches()` (`__init__.py` L149-154 / L739; Phase 2 SDXL separation plan S-4 already flags this for removal/scoping).
   - Consequence for `nunchaku_hswq/linear.py`: do not assume "core double-quantizes INT8". INT8 ConvRot already runs `ck.int8_linear` with ConvRot on BF16 activations via `TensorWiseINT8Layout.linear_input_act` (or `forward_comfy_cast_weights` depending on HSWQ's ops stack). The real hygiene items for the engine are: (a) call `ck.int8_linear` / layout `linear_input_act` directly on the dedicated path, without global `ck_cuda.int8_linear` wrappers; (b) never silently drop `input_act` or `residual` on exception — fail visibly or run an exact eager formula (verified equivalence before use); (c) never materialize an unquantized full FP32 weight matrix unless an explicit, logged fallback policy is in effect.

2. **Claim ② "LoRA residuals run in FP32" — partially true (already corrected in 0.1 E1/E2)**
   - True for Qwen W4A8 and Flux1 W4A8 (`qwen_w4a8_forward.py` L74-75, L143, L183; `flux1_w4a8_forward.py` L66-67, L135, L175). False for Krea2 INT8 and Z-Image NVFP4 (both use activation dtype; `int8_forward.py` L62-80, `zi_nvfp4_forward.py` L488-507). Handled by **H-1** (Phase 3, before Phase 4).

3. **Claim ③ "Loaders turn DynamicVRAM off" — partially true (`HSWQUNetLoaderDisTorch2` only; not a universal property)**
   - `HSWQUNetLoaderDisTorch2` with `hswq_bake=True` (default) calls `clone(disable_dynamic=True)` (`nodes/hswq_unet_distorch2.py` L155), which forces `class_ = ModelPatcher` for a dynamic patcher (`model_patcher.py` L435-437). Handled by **H-2(a)** (with DisTorch placement constraint verified in 0.1 E6).
   - HSWQ's ordinary unet loader `load_unet_hswq_weight_dtype` calls `comfy.sd.load_diffusion_model(unet_path, model_options=model_options)` (`patches/comfy_quant_int8.py` L3607, L3642, L3670) without passing `disable_dynamic=True`, so the patcher class comes from `CoreModelPatcher` (Dynamic when comfy-aimdo is active). So HSWQ Loader does not globally disable DynamicVRAM.

### 7.4 `QuantizedTensor` offload facts — what the source proves, and what must be measured

Verified from `comfy_kitchen/tensor/base.py` and `comfy/ops.py`:

- A quantized `Linear` module's weight is `torch.nn.Parameter(QuantizedTensor(...))` (`comfy/ops.py` L1502-1505). `QuantizedTensor` is a **wrapper subclass** created via `torch.Tensor._make_wrapper_subclass(cls, params.orig_shape, device=qdata.device, dtype=params.orig_dtype)` (`comfy_kitchen/tensor/base.py` L174-186). The real bytes live in `qt._qdata` (`storage_dtype`, e.g. `int8` or packed `uint8`) and `qt._params` (a frozen dataclass `BaseLayoutParams` whose tensor fields include `scale` and format-specific scales, L40-67).
- **Sidecar parameters also exist as separate module parameters**: `_load_quantized_module` registers every `qconfig["parameters"]` entry except `weight_scale` / `weight_scale_2` as its own `module.register_parameter(param_name, torch.nn.Parameter(...))` (`ops.py` L1507-1516) — e.g. `input_scale`, `pre_quant_scale` (and group-scale sidecars depending on format). So a naive `for p in module.parameters(): p.data = p.data.pin_memory()` both misses `_qdata`/`params.scale` as independent tensors and touches wrapper `Parameter` objects and extra sidecar `Parameter`s.
- **`.copy_()` DOES copy a `QuantizedTensor` correctly (CORRECTED from "param.copy_() does not move the contents properly")**:
  - `__torch_dispatch__` dispatches `torch.ops.aten.copy_.default` to `_handle_copy_` (`base.py` L495-508, registered L534), which runs `dst._qdata.copy_(src._qdata, non_blocking=...)` (L505), `dst._params.copy_from(src._params, non_blocking=...)` (L506), and preserves `dst_orig_dtype` (L502, L507).
  - `copy_from` (`base.py` L76+) copies each tensor field in `_tensor_fields()`; `AsymW4A8Int8Layout` `Params.copy_from` also handles `decode_lut` (`w4a8_int8.py` L188-195).
  - Constraints: `src` must be a `QuantizedTensor` with the same `_layout_cls` (`TypeError` otherwise, L497-500), and copying **into a GPU destination `QuantizedTensor`** (`dst` already on GPU with preallocated `_qdata` and `params.scale` on GPU) works via `copy_` — as long as `orig_shape`/storage layout matches. Nunchaku's `copy_params_into` (`nunchaku/utils.py` L354-371) calls `pd.copy_(src_params[name], non_blocking=non_blocking)` on module parameters/buffers, which triggers this handler.
- **`.to(device=...)` on a `QuantizedTensor` moves storage without dequantizing (and `.to(dtype=...)` only changes `orig_dtype`, not dequantize)**:
  - `_handle_to` (`base.py` L459-478): `needs_device` moves `_qdata.to(device=target_device)` and `params.to_device(target_device)` (L468-470); `needs_dtype` only replaces `params.orig_dtype` (`dataclasses.replace(new_params, orig_dtype=target_dtype)`, L475-476) — it does **not** call `dequantize()`.
  - Therefore `NunchakuModelMixin.to_safely`'s refusal of `.to(dtype=...)` on HSWQ's `QuantizedTensor` is **not strictly necessary to prevent dequantization of `module.weight`** — `.to(dtype)` on a `QuantizedTensor` changes `params.orig_dtype` (used later for output/dequant dtype!) rather than expanding storage, while float modules in the model would still be cast. Changing `orig_dtype` on a quantized weight *does* affect subsequent forward behavior (output dtype / dequant dtype), so keeping `orig_dtype` unchanged is still a sensible policy, but for a **different reason** than `to_safely`'s Nunchaku-SVDQ rationale.
- **`pin_memory()` on a `QuantizedTensor` is NOT in `_DISPATCH_TABLE`** (table `base.py` L526-537 has `detach`, `clone`, `_to_copy`, `to.dtype_layout`, `to.dtype`, `contiguous`, `is_contiguous`, `copy_`, `empty_like`, `_has_compatible_shallow_copy_type` — no `pin_memory`). Unhandled ops go to `_dequant_and_fallback` (`base.py` L407-408, L411-412), which calls `args.dequantize()` before running the op.
  - **Implication**: calling `qt.pin_memory()` directly on a `QuantizedTensor` risks dequantizing to FP and returning a plain FP tensor (and assigning that to `p.data` replaces a quantized parameter with a float tensor, exploding CPU RAM). Whereas Nunchaku's plain-tensor `p.data.pin_memory()` works on plain tensors.
  - **Safe design (without calling `qt.pin_memory()` on the wrapper)**:
    - Keep CPU resident storage as **plain tensors**: `qdata_cpu` (`qt._qdata.to(device="cpu").contiguous().pin_memory()`) and pinned plain copies of every tensor field in `qt._params._tensor_fields()` (e.g. `scale`, and any other layout tensor fields).
    - Keep non-tensor `params` metadata (`orig_dtype`, `orig_shape`, layout-specific flags) once per layer in a plain Python structure (not in GPU RAM per transfer).
    - Preallocate the GPU buffer `QuantizedTensor` (`buffer_qt`) and its `_qdata` / `_params` tensors on `device`. For each transfer into the buffer, copy each plain pinned tensor into its corresponding GPU tensor with `gpu_t.copy_(cpu_pinned_t, non_blocking=True)` on `memory_stream` (never touch `buffer_qt`'s Python `_params` dataclass binding in a way that swaps pointers mid-stream; copy tensor fields in place so `buffer_qt` and any cached views keep the same storage addresses).
    - Explicitly manage any extra module-level sidecar `Parameter`s registered by `ops.py` L1515 (`input_scale`, `pre_quant_scale`, etc.) if they are used by the target forward path; never let `nn.Module.to()` sweep buffer blocks in a way that reallocates them. Verify `non_blocking` CPU→GPU copies come from genuinely pinned memory (`cpu_t.is_pinned()` is True — measurable check in Phase 4).
    - **`torch.compile` / PyTorch capture / autograd interaction**: wrapper subclasses inside CUDA graph capture or under `torch.compile` can hit guard/aliasing issues when copying `_params` fields; that is why transfers must target preallocated GPU storage in place and be verified on the real target model.

### 7.5 Target `nunchaku-hswq` engine design (final ideal form)

Package location and target model: **undecided — requires the Owner's instruction** (prior recommendation in the pasted analysis, not confirmed by the Owner: standalone repo location and first target family).

Proposed module layout (English names, separate code paths per format — no shared "common handling with if-branches on format", per the Owner's separation philosophy):

1. `offload.py` — `QuantizedBlockOffloadManager` (engine's Ping-Pong block offload manager)
   - Holds two preallocated GPU buffer blocks (`buffer_blocks` x2), `num_blocks_on_gpu` resident GPU blocks (default 1), pinned plain CPU storage for `_qdata` and every tensor field of `_params` (per 7.4), and separate `compute_stream` / `memory_stream` plus `compute_done` / `memory_done` events (mirroring `CPUOffloadManager` L188-221).
   - `on_gpu_modules` (input projections, norms, time/text embedding, output projection — analogous to Qwen's `img_in`, `txt_in`, `txt_norm`, `time_text_embed`, `norm_out`, `proj_out` at `transformer_qwenimage.py` L456-463) stay resident on GPU; `num_blocks_on_gpu` + 2 buffer blocks bounds GPU weight VRAM (measure actual peak bytes via MCP `system_stats` / `torch.cuda.max_memory_allocated`).
   - Offload activation must hook the model's forward block iteration (per model family — see 7.2 item 1: cannot be done by `ModelPatcher.load` override alone).
   - Must never call `nn.Module.to(device)` on the whole offload-managed model once running (`to` would try to move all CPU blocks to GPU). Enforce via `HSWQModelPatcher` and/or model `to_safely` guard.

2. `patcher.py` — `HSWQModelPatcher` (per-family instances, not replacing global `CoreModelPatcher`)
   - Subclass of `comfy.model_patcher.ModelPatcher` (legacy, non-dynamic) dedicated to models owned by `nunchaku_hswq`, returned by specific HSWQ loader paths only; never assigned to `comfy.model_patcher.CoreModelPatcher` (global assignment would affect all models — forbidden by the separation rule).
   - Override `load` / `detach` / `partially_load` / `patch_model` / `unpatch_model` as needed so ComfyUI's full-model `.to(device_to)` (including legacy `unpatch_model` L1185) never drags CPU blocks onto GPU or touches quantized weights. Keep `object_patches` (model_options / patches_replace / callbacks) working because ComfyUI's samplers and `transformer_options` rely on them.
   - `to_safely` on the model wrapper: reject dtype changes with a clear `ValueError` (protects `orig_dtype` and float submodules), skip whole-model device moves while offload is enabled. **Explicitly check how ComfyUI's `partially_load` / `ModelPatcher` offload eviction interacts**: with an external `offload.py` manager, the manager (not ComfyUI's legacy `partially_load` budget loop) owns block movement; verify `mm.load_models_gpu` bookkeeping (`current_loaded_models`, `model_memory()`, `unload_model_and_clones`) still unloads the model cleanly and frees GPU buffers on `detach`.
   - **LoRA outside block parameters**: keep an external residual table keyed by `(block_idx_or_key, layer_name)` → concatenated `(down_cat, up_cat, offsets)` factorised terms (built from H-1's offset-grouped concatenation logic in `out.dtype`, detached from module parameters). Because buffer blocks receive weights into the same `module` objects (`buffer_blocks` modules are reused for block `i` on parity `i % 2`), binding LoRA by buffer-module parameters would rotate LoRA along with weights — so **the residual forward wrapper must look up the residual by logical layer identity `(block_idx, layer_name)` passed or resolved at call time**, not by `id(module)` alone (a subtlety that must be designed explicitly: when `get_block(block_idx)` returns `buffer_blocks[block_idx % 2]`, the same module object serves different logical blocks on different iterations, so `add_w4a8_lora_residual(self, ...)` keyed on `module` would apply the wrong LoRA unless the current logical block index is set on the buffer module or supplied by the offload loop before each call). This is a critical design point for `patcher.py` + `offload.py` working together.
   - LoRA switching/unloading: rebuild or drop entries in the external residual table only; never re-quantize or reload `QuantizedTensor` weights. `EVIDENCE` residual counters must be maintained per family (reuse H-1 counters semantics).

3. `linear.py` — format-specific forward & fusion (`int8_convrot` / `w4a8` / `nvfp4` strictly separate functions/classes)
   - `int8_convrot` path: compute with `ck.int8_linear` (and `ck.int8_linear` `input_act` / `residual` arguments where supported by comfy_kitchen, or `comfy.ops.linear_input_act` where module forward is bypassed with explicit single residual application per H-3/E10). Do not pass through global `_safe_cuda_int8_linear` or layout-dispatch wrappers that fall back to float32 silently. Never call `dequantize()` on activations (already BF16/FP16 on `int8_tensorwise`).
   - `w4a8` path (`asym_w4a8_int8`): stock grouped-int8 kernel via comfy_kitchen (`asym_w4a8_int8` layout) plus LoRA residual computed in `out.dtype` with H-1 concatenation (no FP32 expansion, no per-term Python GEMM loop).
   - `nvfp4` path: **separate dedicated function** (not shared with INT8/W4A8). Note from prior verification: `nvfp4` in core `quant_ops.py` L222-227 does not set `quantize_input: False` (default True at `ops.py` L1669); HSWQ Z-Image ConvRot NVFP4 uses its own `zi_nvfp4_forward.py` pooled quantization / parity paths (`quantize_nvfp4_act_pooled` L440). Which forward the engine's NVFP4 path uses is a separate decision with 25-seed trajectory verification; it must never be folded into an INT8 common function.
   - On kernel failure: raise with the real error string (shape, K/N, dtype, device, error text) instead of silent float32 fallback — any fallback path, if ever permitted, must be explicit, logged with full details and equivalence-verified.

4. Text encoder during encode — optional dedicated helper (separate module, only if Phase 0 shows core handling is insufficient)
   - Move CLIP/TE to GPU device-only right before encode and back after, only if not already managed by `load_models_gpu` / `sd.py` TE placement. Never change `QuantizedTensor` dtype. Must verify zero double GPU residency with ComfyUI's loader management.

### 7.6 Isolation and "no interference with existing paths" rule

- Existing loaders (`HSWQ Checkpoint Loader` SDXL/SD1.5 branches, `HSWQ UNet Loader` existing options, `HSWQ UNet Loader (DisTorch2)`) remain **1 byte unchanged in behavior** unless Phase 3 explicitly targets them (H-1 W4A8 files, H-2 DisTorch2 node).
- Connecting `nunchaku_hswq` means adding **new, separate loader entry points** (or explicit opt-in widget values on an HSWQ loader, appended last to preserve saved workflow widget order) that return `HSWQModelPatcher` + offload-managed model. Never monkey-patch `comfy.ops.mixed_precision_ops` globally from the engine; pass the engine's ops via `model_options["custom_operations"]` at load time (per-instance ops class, same isolation principle proven in SD1.5 `build_sd15_custom_operations`).
- Do not mix `nunchaku_hswq` offload with DisTorch2 `partially_load` placement or aimdo `ModelPatcherDynamic` on the same model instance. Two owners of block placement = conflicting `.to()` moves and double GPU memory.

### 7.7 Verification gates for Phase 4 (`nunchaku-hswq`)

- **Gate P0 (measurement-only preconditions, under Owner's permission via MCP / approved runs)**:
  - Measure actual `qt.pin_memory()` behavior vs plain `_qdata` pinning (`is_pinned()` True, RAM delta, `isinstance` preserved), confirming 7.4's design works on `python_embeded` torch `2.16.0+cu135` with comfy_kitchen 0.2.45 (kernel/layout versions from MCP `system_stats` logs: comfy_kitchen 0.2.45).
  - Measure that `copy_` into preallocated GPU `QuantizedTensor` works non-blocking from pinned `_qdata` and `_params` fields on a non-default `memory_stream` and produces bit-identical weights to the source (probe within permitted runtime verification).
  - Confirm `mm.load_models_gpu` and `ModelPatcher` clone / cache flows work with the custom `HSWQModelPatcher` (`cached_patcher_init` support if core clone needs it — `model_patcher.py` L433-443).
- **Gate P1 (offload correctness & bit-fidelity)**:
  - Same pack, same ops path, offload OFF (all blocks on GPU) vs offload ON (Ping-Pong CPU offload): compare 25-seed trajectory. Target expectation: trajectories identical or near machine precision (unlike weight-format changes, offload moves the same quantized weights without changing arithmetic; any difference must be explained by measured facts, not assumed zero). Report mean/min cosine, bifurcated count, and max abs latent difference at final step if measured.
  - LoRA correctness with offload ON: LoRA on vs LoRA off, and LoRA A vs LoRA B swap without reloading weights — verify residual table keys match logical block index (7.5 item 2's `id(module)` trap test), and `EVIDENCE` residual hits/layers counts match non-offload runs.
  - VRAM and speed measured: peak GPU weight VRAM (MCP `system_stats` VRAM free before/after load and peak during sampling), wall time (`Prompt executed in ...`), offload ON vs OFF; report numbers, never unmeasured "no slowdown" claims.
- **Gate P2 (25-seed trajectory gate vs FP16 base where applicable)**:
  - Quality acceptance uses Owner's criterion: 25-seed trajectory per-step latent cosine **mean ≥ 0.95 AND 0/25 bifurcated**, plus **direct visual inspection of the VAE-decoded final images**. Never cite PSNR/MSE/dB.
- **Gate P3 (fusion gates per H-3 rule)**:
  - When `linear.py` uses fused `linear_input_act`, verify LoRA residuals and fused `input_act`/`residual` both execute (fused-path log evidence + non-fused fallback has no double residual; NaN/Inf never produced).
- **Gate P4 (non-interference and hygiene)**:
  - With `nunchaku-hswq` installed and after running an `nunchaku_hswq` load, object identity (`is`) of `comfy.ops.mixed_precision_ops`, `comfy.ops._load_quantized_module`, `comfy.model_patcher.CoreModelPatcher`, `ModelPatcherDynamic.load`, and `comfy_kitchen` `int8_linear` layout dispatch entries must be unchanged (unless SD1.5/other pre-existing HSWQ patches own them; compare before/after `nunchaku_hswq` only).
  - Run SD1.5, SDXL (post-Phase 2), Krea2, Z-Image, Qwen, Flux1 regression loads to prove 0 change to existing paths.

### 7.8 Open items (undecided or unmeasured — explicitly not asserted)

- Package location (`nunchaku-hswq` repo path / install method) and first target model family — **requires Owner's specification**.
- Whether `nunchaku_hswq` Phase 4 should run on top of Phase 3's post-H-1/H-2/H-3 loaders for the chosen first family (H-3 fusion availability on that specific model matters).
- Feasibility of `offload.py` integration into the chosen model's forward block loop without global patches (must be per-instance forward wrapping of the specific model architecture; per-family separated implementation).
- Actual GPU VRAM savings, PCIe transfer time vs block compute time overlap, and end-to-end step time with 2 streams + pinned H2D transfers — **unmeasured**.
- Whether ComfyUI 0.50 core already covers TE placement for the target family without a custom TE mover.
- Whether `ModelPatcher.unpatch_model` (`model_patcher.py` L1184-1185 `self.model.to(device_to)`), `load_models_gpu` partially-unload loops, or `LowVramPatch` interact with external buffer blocks in unexpected ways on real runs — must be measured in Phase 0 / Gate P1.

---

## 8. Addendum (2026-12-28): Source-verified corrections and mandatory MCP-only test protocol

This addendum supersedes conflicting statements in the sections above (earlier text is left unmodified for history). Nothing here is implemented. Items marked "source read" were verified by reading the named source lines in this repository, ComfyUI 0.50.0, comfy_kitchen 0.2.45, installed `nunchaku` 1.3.1.post1, or plugin `ComfyUI-nunchaku`. Runtime behavior is not claimed as measured unless stated.

### 8.0 Mandatory test protocol (Owner rule, 2026-12-28) - ComfyUI MCP on the production environment only

1. **All runtime tests, verification gates (Gates A-E and Gate P0-P4, and Phase 0 runtime measurements), and reproductions must run on the production ComfyUI instance through ComfyUI MCP (`source_comfyui_*` tools).**
2. **Self-made test scripts, simplified replacement scripts, standalone `python_embeded` tensor probes, and synthetic test harnesses must NOT be used as a substitute for production verification.**
3. Static source reading is allowed only for static analysis. Results from it must be labeled "source read", never "tested on runtime"; runtime consequences derived from source reading remain **unmeasured** until confirmed on the production instance through ComfyUI MCP.
4. Test prompts are injected only through ComfyUI MCP. Live `custom_nodes` sync, when ordered, is file copy only (never moving live git refs).

### 8.1 Correction to H-3 L132: Qwen Image old FFN formula double-applies GELU

- **Source read**: in `comfy/ldm/qwen_image/model.py`, `FeedForward` builds `self.net = [GELU(...), nn.Dropout(...), Linear(...)]` (L44-47). `self.net[0]` is a **`GELU` module**, not a `Linear`: `GELU.forward` (L22-25) runs `self.proj(hidden_states)` and then `F.gelu(hidden_states, approximate=self.approximate)` (constructed with `approximate="tanh"` at L45).
- `comfy.ops.linear_input_act(linear, x, input_act)` computes **`linear(act(x))`** (`ops.py` L1212 `_eager_input_act(x, input_act)` and `_try_quantized_linear_input_act` passing `input_act` to the kernel). The WAN precedent (`wan/model.py` L195-199 `WanFeedForward(nn.Sequential)` with `linear_input_act(self[2], self[0](x), "gelu_tanh")`) works because **`self[0]` is a bare `Linear`** and `self[0](x)` is pre-activation.
- Therefore the previously written `comfy.ops.linear_input_act(self.net[2], self.net[0](x), "gelu_tanh")` applies `"gelu_tanh"` to an already-GELU'd tensor (**double GELU**), changing the model's computation.
- **Corrected formula**: fuse at the inner projection of `GELU`:
  `comfy.ops.linear_input_act(self.net[2], self.net[0].proj(x), "gelu_tanh")`
  - `self.net[0].proj` is the inner `Linear` of `GELU`, so `self.net[0](x)` (module call on `proj` followed by its GELU) is not applied twice; calling `self.net[0].proj(x)` still executes the inner Linear's own LoRA / residual wrapper once.
  - Keep the mandatory guards: `not self.training` and `self.net[1].p == 0.0` (Dropout at `self.net[1]` skipped only when identity). If `self.net[0].approximate` is ever `"none"`, do not pass `"gelu_tanh"` (match the module's actual approximation).

### 8.2 `linear_input_act` executes an activation-quantizing kernel (W8A8 on `int8_tensorwise`), not a weight-only path

- **Source read**: `comfy.ops.linear_input_act` calls `_try_quantized_linear_input_act` -> `weight.linear_input_act` (`ops.py` L1123, `comfy_kitchen/tensor/base.py` L305-315):
  - For `int8_tensorwise` (`TensorWiseINT8Layout.linear_input_act`, `comfy_kitchen/tensor/int8.py` L327-332), it calls **`ck.int8_linear(x, weight._qdata, ...)`** with `input_act=...`.
  - `ck.int8_linear` (`comfy_kitchen/backends/cuda/__init__.py` L2337-2414) **quantizes the activation to INT8** (e.g. `quantize_int8_rowwise_convrot64` / `quantize_int8_rowwise`) and runs an INT8 GEMM. The `quantize_input: False` flag in `QUANT_ALGOS` (`comfy/quant_ops.py` L242) governs `MixedPrecisionOps.Linear.forward`, **not** this `linear_input_act` call.
  - For `asym_w4a8_int8` (`AsymW4A8Int8Layout.linear_input_act`, `tensor/w4a8_int8.py` L382), it calls `w4a8_int8_linear` with the activation fused `input_act`.
- Consequence: switching a block to `linear_input_act` is **not only a fusion rewrite** - on `int8_tensorwise` layers it explicitly selects an activation-quantizing INT8 path where activation rounding is now present in that layer call. (Which handler a plain `F.linear` on a `QuantizedTensor` reaches at runtime depends on ATen decomposition and the active HSWQ layout-dispatch patches; that is unmeasured by source reading.)
- **Gate C addition**: report 25-seed trajectory gate **against both the pre-change model and the FP16 base reference** on production ComfyUI via ComfyUI MCP, and state per layer type (`int8_tensorwise` vs `asym_w4a8_int8`) which `linear_input_act` backend executed, with a permanent EVIDENCE log line. Do not describe H-3 as an arithmetic-identical optimization unless measured equivalent.

### 8.3 H-3 residual input `inp` definition and non-double-add rule (concrete procedure)

- **Source read**: `add_w4a8_lora_residual(module, inp, out)` (Qwen L127-183; Flux1 L119-175) computes `F.linear(F.linear(inp, down), up)` - LoRA factors belong to the **input of `self.net[2]`** (post-GELU / post-Dropout for the second Linear of `FeedForward`), whereas `linear_input_act(linear, x, input_act)` takes `x` **before** `input_act`.
- Therefore, on the fused branch of a layer that carries a W4A8 residual wrapper (note: on an `int8_tensorwise` pure pack there may be no W4A8 residual wrapper; check `has_w4a8_residual` first):
  - Passing `y_pre` (`self.net[0].proj(x)`) to `add_w4a8_lora_residual` would multiply the LoRA `down` by pre-activation values and is **wrong**.
  - Computing `x_in = act(y_pre)` once eagerly and calling `ck` / layout linear with `input_act=None` plus the residual on `out` with `inp=x_in` avoids both double GELU and a second materialization (evaluate in Phase 0 via MCP measurements).
- **Non-double-add rule (E10)**:
  - Never call `comfy.ops.linear_input_act` blindly and then add the residual unconditionally: if `linear_input_act` falls back to `linear(...)` (`ops.py` L1209-1213, L1226-1228), module `forward` already runs `make_w4a8_linear_forward` (or `arm.py`/SDXL wrappers), adding the residual twice.
  - Decide the branch **before** calling: if the module has a residual wrapper and you take the explicit-residual branch, run the GEMM without entering `linear_input_act`'s module fallback (e.g. call the layout/kernel entry directly on the pre-cast weight only after confirming its `NotImplemented` conditions, or verify eligibility with the exact `ops.py` L1209-1211 conditions plus `weight.linear_input_act` capability) and apply the residual **once** explicitly. Otherwise call stock `self.net[2](...)`, which invokes the wrapper once and no manual residual add.
  - Verify on production ComfyUI via MCP with `EVIDENCE` `residual_hits` delta equal to the expected module count (1x per module per forward, never 2x and never 0x).

### 8.4 H-1 clarifications (W4A8 residual)

- **Flux1 parity caller (source read)**: `nodes/flux1 convrot w4a8/w4a8_comfy_parity.py` L611-614 calls `add_w4a8_lora_residual(self, raw, stock_forward(self, input, *args, **kwargs))`, passing **`raw` (the un-rotated layer input)** as `inp` - not the rotated `input` used in the stock GEMM. This is correct for LoRA factors in the original basis; H-1's `x = inp.to(dtype=out.dtype)` must read `inp` (i.e. `raw`), never the rotated tensor, and Gate A must include a Flux1 run on the parity path through MCP.
- **Cache invalidation**: when adding a per-module `(device, dtype)` factor cache, invalidate it in both `set_w4a8_residual_terms` and `clear_w4a8_residuals` (when a module's terms are dropped, `delattr` the cache attribute as well). Keep `_TERMS_ATTR`, `_KEYS_ATTR`, `_RESIDUAL_HITS`, `_RESIDUAL_LAYERS`, `_COUNTERS` and `log_w4a8_lora_bake_evidence` semantics unchanged.

### 8.5 Corrections and additions to H-2 (DisTorch2 / DynamicVRAM)

1. **E6 correction - `distorch_2.py` patches two global entry points, not only `partially_load` (source read)**: `register_patched_safetensor_modelpatcher()` (`distorch/distorch_2.py` L52-352) installs both `mm.load_models_gpu = patched_load_models_gpu` (**L227**, defined L59-225) and `ModelPatcher.partially_load = new_partially_load` (**L350**), with no restore path.
2. **`patched_load_models_gpu` has no `is_dynamic()` branch (source read)**: it computes `lowvram_model_memory` (L213-218) and calls `loaded_model.model_load(...)` (L223) -> `self.model_use_more_vram(...)` -> `self.model.partially_load(...)` (`comfy/model_management.py` L819, L847). Unlike core `mm.load_models_gpu` (`model_management.py` L965-1013), it never computes `free_for_dynamic` and never passes `for_dynamic` / `pins_required` to `free_memory`.
   - If a `ModelPatcherDynamic` reaches it, `ModelPatcherDynamic.partially_load` (`model_patcher.py` L2256-2273) calls `self.load(device_to, dirty=dirty)` (L2265), ignoring `extra_memory`, so DisTorch block placement (`new_partially_load`) is still skipped - **but** the memory-management path is DisTorch2's, not core DynamicVRAM's.
   - **Phase 0 addition (measure via ComfyUI MCP on production)**: check which `mm.load_models_gpu` implementation is bound (core vs DisTorch2 vs bake-wrapped) before and after using `HSWQUNetLoaderDisTorch2` with `hswq_bake=False`, and read the actual logs (`Model ... prepared for dynamic VRAM loading`, `Module ... has resizing Lora - force loading`, `[MultiGPU DisTorch V2]` lines). Do not assume `clone(disable_dynamic=True)` removal restores core DynamicVRAM memory handling by itself.
3. **`ModelPatcherDynamic.load` asserts (source read)**: `model_patcher.py` L1943 `assert not force_patch_weights` (and L1945+ states `full_load` is not used). Legacy `new_partially_load` uses `force_patch_weights` and `LowVramPatch` semantics that do not map 1:1 onto `ModelPatcherDynamic.load`; keep H-2(a)'s default change conditional on measured Phase 0 results (E6 still holds).
4. **DisTorch2 node import-time global patch & tooltip mismatch (source read)**: `nodes/hswq_unet_distorch2.py` runs `_install_pin_memory_fix()` at import time (L103), replacing `comfy.model_management.pin_memory` globally (L49-100). Also, the `hswq_bake` tooltip says `"OFF = stock ComfyUI path under DynamicVRAM"`, while `override` still calls `super().override` (the HSWQ UNet loader) in both cases and only skips `clone(disable_dynamic=True)` when OFF. Any H-2(a) default change must update the tooltip to state measured behavior and consider whether `pin_memory` global patching belongs to this node.

### 8.6 Corrections and additions to section 7 (Phase 4 `nunchaku-hswq`)

1. **section 7.4 L276 `copy_params_into` / `_handle_copy_` dispatch is unmeasured**: `nunchaku/utils.py` L361-362 calls `pd.copy_(ps)` on elements of `module.parameters()`, which are `torch.nn.Parameter` objects. Whether `Parameter(QuantizedTensor(...))` dispatches `copy_` to `QuantizedTensor.__torch_dispatch__` (`_handle_copy_`, `tensor/base.py` L495-508) or performs a plain `Parameter` copy cannot be confirmed by source reading alone, and `python_embeded` hand-made tensor probes are forbidden by 8.0. **Gate P0 must measure** (via a ComfyUI MCP-approved execution path on production) whether `isinstance(module.weight, QuantizedTensor)` holds and whether `module.weight.copy_` / `copy_params_into` actually copies `_qdata` and `_params` values (bit-compare against source). The 7.4 plain-tensor copy design (copying `_qdata` and each `_params` tensor field directly into preallocated GPU tensors on `memory_stream`) remains the primary design and avoids relying on `Parameter` dispatch.
2. **section 7.2 item 2 / section 7.5 `patcher.py` - include `eject_model()`**: `NunchakuModelPatcher.detach` (`ComfyUI-nunchaku/model_patcher/common.py` L31-41) calls `self.eject_model()` before `to_safely`. `ModelPatcher` base methods `patch_model`, `unpatch_model` (L1184-1185 `self.model.to(device_to)`), `eject_model`, `partially_load`/`partially_unload` and `detach` all form possible whole-model `.to()` paths; `HSWQModelPatcher` must override or guard all of them consistently with `offload.py`, not only `load`/`detach`.
3. **section 7.5 `mm.load_models_gpu` / Gate P0 / Gate P4 - account for global wrappers**: `mm.load_models_gpu` can be wrapped globally by DisTorch2 (`distorch_2.py` L227, no restore), Qwen/Flux1 W4A8, Krea2 and Z-Image bake wrappers, and `_patch_load_models_gpu_int8_nunchaku_handoff`. Gate P0 must record and measure `mm.load_models_gpu` identity/behavior on production ComfyUI via MCP in the actual process state where `nunchaku_hswq` runs, and Gate P4 must verify `nunchaku_hswq` itself does not alter `mm.load_models_gpu` identity.
4. **section 7.5 `linear.py` `int8_convrot` alignment with 8.2**: when calling `ck.int8_linear` / `linear_input_act` on the engine path, remember that these functions quantize activations to INT8 (with ConvRot rotation) - which is an explicit engine arithmetic choice, distinct from the `quantize_input: False` weight-only branch of `MixedPrecisionOps.Linear`. State this explicitly per format in `linear.py` and judge it with Gate P2 (25-seed trajectory gate vs FP16 base where applicable, plus direct visual inspection of VAE-decoded images via ComfyUI MCP outputs).

---

## 9. Progress Addendum (2026-12-31): Current status of Phase 2 and H-1 / H-2 / H-3 / Phase 4

Following the same rule as Section 8, this addendum does **not** rewrite earlier text. Earlier status claims (`Phase 2 ... is not implemented yet` in the header Position line, `Phase 2 (planned, not implemented)` in 7.1 item 2, and the Krea2 / wrapper assumptions in E11 and 7.3 that refer to `nodes/krea2_convrot_int8/` or Krea2's own `apply_comfy_quant_int8_patches`) are kept as historical records; **this Section 9 supersedes them where they differ**. Line numbers below were read on 2026-12-31 at repository HEAD `25b2e9d` (`origin/main` = local HEAD). No new runtime Gates were executed for this document update itself (the functional runtime results cited below are either earlier release records or the MCP runs performed earlier on 2026-12-31 for the SDXL removal).

### 9.1 Phase 2 (SDXL ConvRot INT8 separation) status

- **Checkpoint-loader separation and UNet-loader SDXL cleanup: implemented, pushed and smoke-verified on production MCP.**
  - The SDXL checkpoint loader branch (`HSWQCheckpointLoader` `weight_dtype="SDXL ConvRot INT8"`) was separated from global `apply_comfy_quant_int8_patches()` in v3.8.4 (`a2ae562`, `b2af3a2`).
  - Commit `25b2e9d0b8c630bcfcfcafcf9c8fb45c37ef08dc` (`Remove the leftover SDXL fast-path code from the UNet loader and update the plan status`) pushed the follow-up cleanup: the SDXL-specific fast-path arm block in `load_unet_hswq_weight_dtype`, plus `_model_is_sdxl_unet`, `_load_sdxl_convrot_fast`, `_SDXL_FAST_MOD` and `nodes/sdxl_convrot_int8/sdxl_convrot_fast.py`, were removed (the shared `elif is_int8` load logic itself was left AST-identical). This is a normal commit (`gpg=N`, no signature), pushed without force (`6a11570..25b2e9d`); tag `v3.8.7` unchanged.
  - Runtime check on the restarted post-removal server (PID 16948, via ComfyUI MCP `enqueue_workflow` / `clear_vram` / `get_image`): MOSS plain INT8 through `HSWQ UNet Loader` (`status_str: success`, 45.65 s, plain-DiT stock branch) and SDXL INT8 through `HSWQCheckpointLoader` (`status_str: success`, 17.74 s, local MixedPrecisionOps path, 583 Linear / 7 quantized Conv2d) both produced directly viewed normal images with 0 `unet unexpected`, 0 `[HSWQ None-guard]`, 0 `Tried to unpin` and 0 `Traceback`.
- **Not yet complete in Phase 2 (tracked in the SDXL separation plan section 8):** strict Gate A `is` identity checks (unmeasured), Gate B CLIP DEBUG `unexpected` and per-module `convrot` inspection, the 25-seed trajectory gate has not been re-run after `25b2e9d`, remaining Gate D pairs (Qwen W4A8 ordering pairs, `.config`-keyed LoRA, Z-Image NVFP4 parity reference), `cached_patcher_init` `disable_dynamic` propagation (unfixed), per-instance SDXL LoRA dependency measurement, and global cleanup of shared `apply_comfy_quant_int8_patches()`.

### 9.2 E11 / section 7.3 global-wrapper facts updated (source-verified)

- `nodes/krea2_convrot_int8/` (4 files) was deleted in v3.8.5 (`a0b1565`). Plain ConvRot INT8 DiT packs (Krea2 / MOSS, no `needs_conv2d` blocks) load via the stock branch `if is_int8 and is_convrot and not needs_conv2d:` in `load_unet_hswq_weight_dtype` (`_stock_int8_unet_load_scope()`) without calling `apply_comfy_quant_int8_patches()`; text-encoder runs for `KREA2` / `MOSS_IMAGE` were likewise isolated into a stock kitchen scope in v3.8.5 (`2a4adf1`). v3.8.5 records 25/25 seed `max_diff=0` against clean-boot baseline for Krea2 (no LoRA and with LoRA) after Qwen W4A8 runs.
- `apply_comfy_quant_int8_patches()` itself **still exists** and still arms globals when called. Current callers outside the isolated SDXL checkpoint path (grep at `25b2e9d`): `patches/comfy_quant_int8.py:3460` (SAM3 gate), `patches/comfy_quant_int8.py:3806` (UNet `elif is_int8`), `nodes/flux1 convrot w4a8/flux1_w4a8_load_unet.py:64`, `nodes/qwen image convrot w4a8/qwen_w4a8_load_unet.py:70`, `nodes/zimage_convrot_nvfp4/load_unet.py:162`, `nodes/hswq_load_convrot_int8_sam3.py:138`, `nodes/hswq_sam3_detect.py:172`. Therefore E11's concern (special families re-arming shared globals on their own load) still applies to Qwen W4A8, Flux1 W4A8 and Z-Image NVFP4 (`load_unet.py`) loads, though not to Krea2's retired package.

### 9.3 H-1 / H-2 / H-3 current code status (source-verified on 2026-12-31)

- **H-1 (W4A8 LoRA residual in `out.dtype` with offset-grouped concatenated low-rank GEMM and slice add): NOT IMPLEMENTED (source-verified).**
  - `add_w4a8_lora_residual` in both `nodes/flux1 convrot w4a8/flux1_w4a8_forward.py` (L117-L170) and `nodes/qwen image convrot w4a8/qwen_w4a8_forward.py` (L125-L180) still: (a) normalizes `down` / `up` to `torch.float32` at registration (Flux L64-L65, Qwen L72-L73), (b) converts activation `x_f = inp.to(dtype=torch.float32)` (Flux L133, Qwen L141), and (c) loops over every term `for down, up, scale, offset in terms:` computing two separate `F.linear` calls `F.linear(F.linear(x_f, down), up) * scale` (Flux L138, Qwen L146). For `offset` it allocates a `torch.zeros(..., dtype=delta.dtype)` dense tensor and writes the slice (Flux L147-L153, Qwen L155-L161), then sums with `total = delta if total is None else total + delta` (Flux L160, Qwen L168).
  - There is no `out.dtype` activation residual, no `down_cat` / `up_cat` offset-group concatenated GEMM, and no direct slice-add. Related separate fix only: commit `068ac3d` resets the W4A8 term counters on load so the evidence line reports 600 instead of accumulating (this does not implement H-1).
  - Gate A (25-seed trajectory gate, direct visual check, EVIDENCE counts before/after, wall time before/after) has **not been run** for H-1.
- **H-2(a) (`HSWQUNetLoaderDisTorch2` DynamicVRAM / legacy patcher forcing and DisTorch placement): PARTIALLY ADVANCED WITH A DIFFERENT DESIGN (v3.8.5, `5bbbe6c` / `bc63aed`), NOT CLOSED BY PLAN GATE B.**
  - Current code in `nodes/hswq_unet_distorch2.py` `override` (from L145) no longer relies only on post-load `clone(disable_dynamic=True)`:
    - Plain ConvRot INT8 (`wd` in `int8_tensorwise` / `default` with `int8_tensorwise` + convrot and no Conv2d blocks): `hswq_bake` is popped from kwargs (`kwargs.pop("hswq_bake", None)`) and `disable_dynamic=True` is passed into the loader so it loads **non-dynamically once directly**, letting DisTorch `partially_load` placement run while keeping `_distorch_v2_meta` and tags (both `hswq_bake` ON and OFF take this branch for plain INT8).
    - HSWQ hybrids (`Z Image ConvRot NVFP4`, `QwenImage ConvRot W4A8`, `Flux1 ConvRot W4A8`, plus `default` auto-detect): `kwargs["disable_dynamic"] = _hybrid_bake` where `_hybrid_bake = bool(kwargs.pop("hswq_bake", True))`. So `hswq_bake` ON loads non-dynamically once inside each family's loader scope, and `hswq_bake` OFF keeps DynamicVRAM (where DisTorch2 block placement does not run).
    - Other remaining formats: post-load `patcher.clone(disable_dynamic=True)` still exists when `hswq_bake` is true and the patcher is dynamic (L223-L231 area).
  - Measured results recorded in v3.8.5 changelog / release notes (production ComfyUI MCP):
    - Plain INT8: Krea2 at `virtual_vram_gb=8.0` placed **149 layers / 8,155.21 MB (61.6%)** on CPU and 112 layers on `cuda:0`, with LoRA strengths 0.0, 0.5 and 1.0 giving distinct clean images (visual check); MOSS at `virtual_vram_gb=3.0` placed **113 layers / 3,066.52 MB (56.8%)** on CPU with working LoRA. VBAR model sizing on `_hswq_stock_plain_int8` models was fixed to count real resident bytes (`qdata` + `scale`) instead of logical `numel() * element_size()`, correcting Krea2's sizing from an inflated 23.88 GB to its actual 12.92 GB so it is no longer swallowed by the GPU quota.
    - Hybrids with `hswq_bake=ON`: Z Image NVFP4 (TC) at 3.0 placed **136 layers / 3,048.95 MB (66.2%)** on CPU, Qwen Image W4A8 at 8.0 placed **496 layers / 8,187.34 MB (60.5%)** on CPU (all 600 W4A8 residuals executing, `residual_hits=24000`), Flux1 W4A8 at 5.0 placed **200 layers / 5,119.84 MB (59.7%)** on CPU - all producing visually clean images with active LoRA and returning to `max_diff=0` against the pre-LoRA baseline when LoRA was removed.
  - Scope limits and remaining gaps:
    - Recorded scope of DisTorch2 support on this node: **SD1.5 / SDXL Conv2d INT8 packs and non-quantized BF16 / FP16 UNets are out of scope** (use `HSWQCheckpointLoader` or upstream ComfyUI-MultiGPU DisTorch2). `hswq_bake=OFF` keeps DynamicVRAM and DisTorch2 placement does not run; `expert_mode_allocations` remains untested; Z-Image NVFP4 parity was not in scope.
    - Plan Gate B items not fully measured/closed: before/after core-log leftover key classification, 25-seed trajectory gate and before/after VRAM comparison under H-2(a) change set, and behavior on `hswq_bake=OFF`.
    - From 8.5 item 4 (still open): `hswq_bake` tooltip at L135-L139 still says `"OFF = stock ComfyUI path under DynamicVRAM"` and `"ON = HSWQ path (HSWQ LoRA bake + legacy patcher ...)"`, which does not describe plain INT8 always passing `disable_dynamic=True` or hybrids loading directly inside family loader scopes. Import-time `_install_pin_memory_fix()` still replaces `comfy.model_management.pin_memory` globally (defined at L45, called at **L110** - line shifted from the earlier L103 citation).
- **H-2(b) (measure and absorb leftover patches after bake, including hybrid `int8_tensorwise` protect keys): NOT IMPLEMENTED / INCOMPLETE (source-verified).**
  - Both W4A8 bake modules still skip non-W4A8 formats without absorbing them from `patches`: `module is None or getattr(module, "quant_format", None) != "asym_w4a8_int8": skipped += 1` in Qwen `qwen_w4a8_lora_bake.py` (L141-L142 area; same in `nodes/flux1 convrot w4a8/w4a8_lora_bake.py` L141-L142), and the log still reports `(skipped non-W4A8 keys=...)`. `clear_w4a8_residuals(model, keep_keys=set(baked_keys))` (L162) manages the external residual tables on LoRA changes, not absorption of core's remaining `ModelPatcher.patches` entries. Gate B(b)'s core leftover-key measurement and 25-seed gate have **not** been run.
- **H-3 (block fusion via `comfy.ops.linear_input_act` per family, with double-residual and Qwen Dropout guards): NOT IMPLEMENTED (source-verified).**
  - `nodes/` and `patches/` contain **0** direct `linear_input_act(` call sites. The `linear_input_act` references in `nodes/hswq_torch_compile.py` (L23, L225-L256 `_patch_linear_input_act_for_compile`) only wrap `comfy.ops.linear_input_act` as opaque to `torch._dynamo` for MOSS-Image's existing internal call (whose `MOSSImage` block is core/model code, not an HSWQ fusion edit). None of the H-3 fusion formulas (8.1 corrected GELU form, 8.2 activation quantization handling, 8.3 `inp` non-double-add rule) have been implemented. Gate C has **not** been run.

### 9.4 Phase 4 (`nunchaku-hswq` engine package) status

- **Not started (verified on 2026-12-31).** No `nunchaku_hswq` package/module exists inside this repository, and no sibling `*nunchaku*hswq*` directory exists in the host's GitHub repositories folder. Sections 7 and 8.6 (`offload.py`, `patcher.py` `HSWQModelPatcher`, external LoRA table `keyed by (block_index, layer_name)`, `linear.py` per-format kernels, Gate P0-P4 and Open Items) remain unimplemented design with unmeasured items; Phase 4 must not be represented as started until it is built and passed through its MCP gates.

### 9.5 Updated phase / gate checklist (supersedes completion readings of Sections 1, 3, 4, 7)

- [x] Phase 1 (SD1.5 ConvRot INT8 isolation) - completed and released earlier (v3.8.3); unchanged by `25b2e9d`.
- [x] Phase 2 main separation and UNet cleanup - SDXL Checkpoint loader separated (v3.8.4), leftover UNet-loader SDXL code removed and pushed (`25b2e9d` on `origin/main`), smoke-verified on new PID 16948 via MCP.
- [ ] Phase 2 residual items in the SDXL separation plan (Gate A strict `is`, Gate B CLIP DEBUG unexpected / `convrot` module check, 25-seed re-run on `25b2e9d` if required, remaining Gate D pairs and `.config` LoRA, `cached_patcher_init` `disable_dynamic`, shared `apply_comfy_quant_int8_patches()` global cleanup) - still open; see SDXL plan section 8.
- [x] This plan's read-only source status review updated (Section 9.3). Runtime Phase 0 baseline measurements (current W4A8 module term/offset counts, full leftover-patch lists by family, pre-change 25-seed baselines and timings) have **not** been collected and require Owner's explicit order.
- [ ] Phase 1 (H-1 on Qwen W4A8 and Flux1 W4A8 forward files; Gate A / D / E) - not started (`add_w4a8_lora_residual` still FP32 per-term loop).
- [ ] Phase 2 of this POST plan (H-2(a) / H-2(b); Gate B / D / E) - partially advanced for `hswq_bake=ON` DisTorch placement in v3.8.5, but Gate B not closed (residual `clone` path, `hswq_bake=OFF` placement, tooltip/`pin_memory` audit, H-2(b) absorption, 25-seed / VRAM / leftover-key gates).
- [ ] Phase 3 (H-3 `linear_input_act` fusion per family; Gate C / D / E) - not started (0 `linear_input_act(` calls in loader code).
- [ ] Phase 4 (`nunchaku-hswq` package; Gates P0-P4, D, E) - not started.
- [ ] Final cross-plan report with all measured values and all still-unmeasured items explicitly separated (commit and push only on Owner's explicit instruction).

## 10. Progress Addendum (2027-01-02): Phase 2 closed (v3.9.0) and post-SDXL plan status re-verified

This addendum does not rewrite earlier text. Status statements that conflict with this section (the header Position line "Phase 2 ... is not implemented yet", 9.1 "Not yet complete in Phase 2", 9.2 caller line numbers at `25b2e9d`, and the 9.5 "Phase 2 residual items" unchecked entry) are kept as historical records and are superseded here where they differ. All facts below were verified on 2027-01-02 at repository HEAD `ac6c9c11f24096f79750e4b4b0c4e5060c00981f` (`main` = `origin/main`, working tree clean).

### 10.1 Phase 2 (SDXL ConvRot INT8 separation) is complete and released as v3.9.0

- The SDXL separation plan (`md/2026-12-27_sdxl_convrot_int8_global_patch_separation_plan.md`) now records all Gates complete/closed, a final report (Sections 9-19) and 0 unchecked checklist items:
  - Gate A: strict `is` identity 26/26 unchanged (24 `same` + 2 `unchanged_absent`); prompt-worker-thread scope flags not active (Section 9).
  - Gate B: measured and formally accepted by Owner, including the missing two log lines deviation (Sections 10, 16).
  - Gate C: LoRA-free re-run PASS (mean final cosine 0.9504542, bifurcated 0/25); LoRA-enabled FAIL (mean 0.9490918 < 0.95; bifurcated 0/25) closed by Owner ruling as HSWQ quantized-model accuracy, not a loader defect (Sections 11, 15).
  - Gate D: complete - `.config`-keyed LoRA fix and verification, Qwen W4A8 ordering pairs, Z-Image hybrid TC ordering pairs, all `max_diff=0` (Sections 13, 14).
  - Shared wrapper removal: commit `3e8c649` removed the 5 log/LoRA wrappers and `_patch_checkpoint_loader_simple_int8_scope` (432 deletions, 0 insertions); functional shared apply pieces were retained per Owner clarification (Section 17).
  - SDXL LoRA effectiveness without global wrappers: measured with stock `LowVramPatch.__call__` and `ModelPatcherDynamic.load`; no per-instance SDXL patcher is required for this measured path (Section 19).
- Additional commits and release steps after `25b2e9d`:
  - `e53e47a` Fix HSWQ load_lora_counted .config key handling and Status counting.
  - `0a01c7b` SDXL ConvRot INT8 loader audit fixes: device option routing (`model_options["load_device"]` / `te_model_options["load_device"]`), partial reload factories (`output_model` / `output_clip`), and wrapper unwrap (`_resolve_base_comfy_ops_callable`, local base `_load_quantized_module` scope). Non-regression outputs `max_diff=0` (IDAT unchanged); Gate A identity 26/26 unchanged.
  - `cf9bfba` version bump to 3.9.0; `6754528` v3.9.0 changelog entry; `6578492` v3.9.0 EN/ZH release notes; `c6a9e8e` bilingual release-note sync; `ac6c9c1` v3.9.0 release notes updated with the `0a01c7b` audit fixes (Verified).
  - Tag `v3.9.0`: annotated signed tag object `4123a34caba696fc74ab402da1c014af5a26784a` -> commit `ac6c9c11f24096f79750e4b4b0c4e5060c00981f`. GitHub Release `v3.9.0` is published (`isDraft=false`, `isPrerelease=false`).
- Items not reflected in the SDXL separation plan body (instruction scope for 2027-01-02 was code plus release notes): `0a01c7b` and the DiT-lock measurement are recorded in the v3.9.0 release notes (`release/_release_v3.9.0_body_en.md` Section 4 / 4.5) but not appended to the SDXL separation plan document; the v3.9.0 changelog entry does not include `0a01c7b`.
- Phase 2 residuals recorded in SDXL plan Sections 18.2 / 19 (not blocking Phase 2 closure): the individual necessity of `_patch_comfy_kitchen_rms_rope_fallback` for SDXL is unmeasured (retained globally as the Blackwell sm_120 safety fallback); the pre-change SDXL 25-seed value for the old custom Linear INT8 path and the `int8_linear_calls` comparison are not recorded; SDXL plan Section 18.2 still contains the old sentence "the current design uses stock MixedPrecisionOps (dequant + FP linear)", which conflicts with the DiT-lock measurement (10.3) - the release notes Section 4.5 record the correction, the plan body is not edited; `device="cpu"` sampling execution itself is unmeasured (only the `load_device` values were measured).

### 10.2 Shared global patch state at HEAD `ac6c9c1` (after `3e8c649`)

- `apply_comfy_quant_int8_patches()` remains at `patches/comfy_quant_int8.py` L3172. At HEAD it arms: `_patch_comfy_kitchen_rms_rope_fallback`, `_patch_comfy_kitchen_int8_gemm_fallback`, `_patch_lowvram_patch_float_intermediate`, `_patch_model_patcher_dynamic_int8_lora_bake`, `_patch_load_models_gpu_int8_nunchaku_handoff`, `_patch_controllora_int8_dequant`, `_patch_ops_decode_and_conv`, `_patch_convert_old_quants`.
- Removed in `3e8c649` (0 remaining occurrences at HEAD): `_patch_checkpoint_loader_simple_int8_scope`, `_patch_model_patcher_lora_logs`, `_patch_lora_loader_name_context`, `_patch_loras_folder_path_name`, `_patch_load_torch_file_lora_name`, `_patch_load_lora_key_counts`. The HSWQ global wrap of `comfy.sd.load_checkpoint_guess_config`, the LoRA-name/path log wrappers and the key-count wrapper no longer exist; SDXL plan Section 17 measured stock identities after a fresh restart (`comfy.lora.load_lora` = core, `comfy.sd.load_lora_for_models` = core, `nodes.LoraLoader.load_lora` = stock, `ModelPatcher.patch_weight_to_device` = stock).
- Current callers of `apply_comfy_quant_int8_patches()` (grep at HEAD `ac6c9c1`): `patches/comfy_quant_int8.py:3079` (`_patch_load_state_dict_guess_config_int8`, SAM3 gate), `patches/comfy_quant_int8.py:3415` (`load_unet_hswq_weight_dtype`, `elif is_int8` branch), `nodes/flux1 convrot w4a8/flux1_w4a8_load_unet.py:64`, `nodes/qwen image convrot w4a8/qwen_w4a8_load_unet.py:70`, `nodes/zimage_convrot_nvfp4/load_unet.py:162`, `nodes/hswq_load_convrot_int8_sam3.py:138`, `nodes/hswq_sam3_detect.py:172`.
- E11 still applies: Qwen W4A8, Flux1 W4A8, Z-Image NVFP4 and SAM3 loads still call `apply_comfy_quant_int8_patches()` on their own loads and arm these global patches; Krea2's package remains retired (9.2).

### 10.3 DiT-lock baseline fact (measured 2027-01-02; Owner ruling: keep as is)

- In this installation, the process baseline `comfy.ops.mixed_precision_ops`, `comfy.ops._load_quantized_module`, `cast_bias_weight`, `resolve_cast_module_with_vbar` and `MixedPrecisionOp.can_use_quantized_matmul` are prestartup wrappers installed by `patches/comfy_dit_quant_lock.py` (`co_filename = "<hswq-dit-lock ...>"`), not pristine ComfyUI 0.50.0 functions.
- Measured A/B (2 KSampler steps, same loader/process): SDXL UNet 583 quantized Linear layers call `int8_linear` 1,166 times (583 x 2) both with and without DiT-lock, with `QuantizedTensor.dequantize` 0 times. CLIP: with DiT-lock, 132 quantized Linear layers call `int8_linear` 132 times per encode and dequantize 0 times; without DiT-lock (stock logic) 266 CLIP Linear are `full_precision_mm=True`, `int8_linear` 0 times, dequantize 132 times (FP `F.linear`). Removing DiT-lock changes the output (2-step latent_sum -65217.5859375 -> -65785.09375, latent_norm 955.203 -> 958.662).
- Owner ruling (2027-01-02): DiT-lock is kept as is. Do not remove it and do not switch CLIP to FP `F.linear`; describe the current SDXL path as UNet and current CLIP running `int8_linear` through DiT-lock.
- Consequence for this plan: any identity baseline (Gate P4 and future gates) must treat these DiT-lock wrappers as pre-existing process baseline, like the other import-time wrappers listed in SDXL plan Section 9.2, and compare before/after `nunchaku_hswq` only. Statements elsewhere in this document that read "stock ops" / "stock MixedPrecisionOps" for the SDXL path are to be read together with this measured baseline fact.

### 10.4 H-1 / H-2 / H-3 / Phase 4 status re-verified at HEAD `ac6c9c1`

- H-1 (W4A8 LoRA residual): NOT IMPLEMENTED. Qwen `nodes/qwen image convrot w4a8/qwen_w4a8_forward.py` L72-73 (down/up cast to float32 at registration), L141 (`x_f = inp.to(dtype=torch.float32)`), L146 (per-term `F.linear(F.linear(x_f, down), up) * scale` loop), L181 (FP32 add then cast to out.dtype); Flux1 `nodes/flux1 convrot w4a8/flux1_w4a8_forward.py` L64-65, L133, L138, L173. No offset-group concatenated GEMM, no slice add, no out.dtype residual. Gate A not run.
- H-2(a) (DisTorch2 / DynamicVRAM): still the v3.8.5 partial state. `nodes/hswq_unet_distorch2.py` L174-175 (plain INT8: `hswq_bake` popped, `kwargs["disable_dynamic"] = True`), L214-215 (hybrids: `kwargs["disable_dynamic"] = _hybrid_bake`), L227 (`patcher.clone(disable_dynamic=True)` when `hswq_bake` ON); `_install_pin_memory_fix()` still runs at import time (defined L45, called L110; global `comfy.model_management.pin_memory` replacement). Gate B not closed.
- H-2(b) (leftover patches): NOT IMPLEMENTED. Qwen `qwen_w4a8_lora_bake.py` L141-142 and Flux1 `w4a8_lora_bake.py` L141-142 still skip any module whose `quant_format != "asym_w4a8_int8"` (`skipped += 1`) and leave those keys in `patches`; family leftover-key counts not measured.
- H-3 (block fusion via `comfy.ops.linear_input_act`): NOT IMPLEMENTED. `linear_input_act(` appears in `nodes/` and `patches/` only in the docstring of `nodes/hswq_torch_compile.py` L228; L225-256 `_patch_linear_input_act_for_compile()` (called at L464) wraps `comfy.ops.linear_input_act` as opaque to dynamo for MOSS-Image's existing core call - not an H-3 fusion site. No H-3 formula implemented; Gate C not run.
- Phase 4 (`nunchaku-hswq`): NOT STARTED - no `nunchaku_hswq` package/module exists in the repository.
- Phase 0 read-only measurements of this plan (W4A8 term/offset counts, full leftover-key classification per family, pre-change 25-seed baselines and timings) remain uncollected and require the Owner's explicit order.

### 10.5 Updated checklist (as of 2027-01-02; supersedes the matching entries of 9.5)

- [x] Phase 1 (SD1.5 ConvRot INT8 isolation) - completed and released (v3.8.3); unchanged.
- [x] Phase 2 main separation and UNet cleanup - v3.8.4 / `25b2e9d` (Section 9), then SDXL separation plan Sections 9-19: Gates A-E complete/closed, audit fixes `0a01c7b`, shared wrapper removal `3e8c649`, v3.9.0 released and Verified (HEAD `ac6c9c1`).
- [x] Phase 2 residual items (9.5 entry) - resolved on 2027-01-02 as listed in 10.1; remaining unmeasured items recorded in SDXL plan Sections 18.2 / 19 (non-blocking).
- [x] This plan's read-only source status review updated (9.3; re-verified 10.4 at `ac6c9c1`). Phase 0 runtime baseline measurements not collected (Owner order required).
- [ ] Phase 1 (H-1 on Qwen W4A8 and Flux1 W4A8 forward files; Gate A / D / E) - not started (re-verified 10.4).
- [ ] Phase 2 of this POST plan (H-2(a) / H-2(b); Gate B / D / E) - partially advanced for `hswq_bake=ON` DisTorch placement in v3.8.5; Gate B not closed; H-2(b) not implemented (re-verified 10.4).
- [ ] Phase 3 (H-3 `linear_input_act` fusion per family; Gate C / D / E) - not started (re-verified 10.4).
- [ ] Phase 4 (`nunchaku-hswq` package; Gates P0-P4, D, E) - not started (re-verified 10.4).
- [ ] Final cross-plan report with all measured values and all still-unmeasured items explicitly separated (commit and push only on Owner's explicit instruction).
