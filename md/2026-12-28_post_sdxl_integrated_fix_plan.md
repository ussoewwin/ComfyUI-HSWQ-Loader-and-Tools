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
- Each phase: live sync by file copy only; the Owner restarts ComfyUI manually; commit/push only on the Owner's explicit instruction.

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
