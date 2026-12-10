<table align="center">
  <tr>
    <td align="center" bgcolor="#3478ca" width="88" height="36"><font color="#ffffff"><b>EN</b></font></td>
    <td align="center" bgcolor="#e5e7eb" width="88" height="36"><a href="https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/blob/main/zhmd/v3.8.0.md"><font color="#4b5563"><b>中文</b></font></a></td>
  </tr>
</table>

## Overview

**The MOSS-Image prompt enhancer now works on Instruct checkpoints as well as Thinking checkpoints, and the CLIP INT8 GEMM no longer runs while its weight is still offloaded.**

Both defects sat on the same text-generation path, and both were found by running the node against two published checkpoints of the same architecture — one Thinking, one Instruct.

**The closed `<think>` turn was not universal.** The enhancer always appended an empty, pre-closed thinking block so a Thinking checkpoint would skip its reasoning and answer immediately. An Instruct checkpoint does not treat that block as a directive; measured on `Huihui-Qwen3-VL-4B-Instruct-abliterated_hswq_convrot_int8.safetensors` the generation ended after `user` — four tokens, an immediate end token — and the whole `max_length` budget was spent without producing a caption, so the request came back unchanged. The node now tries the closed turn first (the Thinking path is untouched) and, only when the result is not a real caption, retries on a plain assistant turn. Whichever attempt produces usable text is kept.

**The INT8 GEMM read its weight outside ComfyUI's cast context.** `patches/clip_int8_gemm/arm.py` took `self.weight` directly instead of going through `CastBiasWeightContext`, so a weight that was still offloaded to the host reached `comfy_kitchen`'s `int8_linear`, whose first step is `weight.to(device=x.device)` — a host-to-device copy. Inside CUDA graph capture that copy is rejected (`Cannot copy between CPU and CUDA tensors during CUDA graph capture unless the CPU tensor is pinned`), which failed text generation outright rather than degrading it. The INT8 GEMM is now used only when the weight is already on the compute device; otherwise the stock body runs and brings the weight over on the loader's stream.

The release also carries the documentation for both behaviours, a **replaced set of example workflows** (the previous 35 files are withdrawn in favour of a complete MOSS-Image text-to-image graph), and a link to that workflow from the prompt-enhancer section.

---

## Features

- **Thinking and Instruct checkpoints both supported**: the closed `<think>` turn is tried first; an Instruct checkpoint that answers it with nothing usable falls back to a plain assistant turn automatically. No manual selection between the two families.
- **Verified checkpoints stated explicitly**: the README names the two checkpoints the behaviour was measured on, both published in [`ussoewwin/qwen3_4b_8b_abliterated_fp16_convrot_int8`](https://huggingface.co/ussoewwin/qwen3_4b_8b_abliterated_fp16_convrot_int8), and states that the text-only and FP16 files in that repository are outside this node's verified set.
- **Image analysis requires a vision-language checkpoint**: when an `image` is supplied, only a VLM can read it. The README now says so, and says to leave `vision_llm` at `none` and send no image when the connected text encoder is text-only.
- **CLIP INT8 GEMM defers when the weight is not resident**: the residual GEMM keeps its speed when the weight is on the compute device, and yields to the stock body (which moves the weight on the loader's stream) when it is not, instead of raising inside a capture.
- **A complete MOSS-Image example workflow**: [`example_workflows/moss t2i.json`](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/blob/main/example_workflows/moss%20t2i.json) wires the enhancer into a full text-to-image graph — `expanded_caption` feeds `CLIPTextEncode`, `conditioning` goes to `HSWQ Sampler`.
- **Bilingual documentation**: README, changelog, and these release notes are kept in English and 中文.

---

## Compatibility

- **Nothing to migrate**: node names, `weight_dtype` options, file names, and the sampling path are unchanged. The Thinking behaviour of the prompt enhancer is identical to v3.7.9.
- **Instruct checkpoints gain a working path**: an Instruct checkpoint that previously returned the request unchanged now produces a caption. No workflow edit is needed — the same node handles both.
- **INT8 GEMM scope**: the CLIP INT8 GEMM still runs whenever the weight is resident on the compute device. The stock path is used only while the weight is offloaded, so a run that used to fail during capture now completes.
- **Example workflows**: the 35 previous example files are removed in this release and replaced by `moss t2i.json`. Anyone who referenced the old paths should take the new one.
- **Verified checkpoints**: the two ConvRot INT8 checkpoints published in the repository above (Thinking and Instruct). Other checkpoints, including the text-only Qwen3 4B / 8B variants, are not vision-language models and are outside the verified set.

---

## Links

- **Changelog**: see [`changelog.md`](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/blob/main/changelog.md) (v3.8.0 entry).
- **Chinese release notes**: [`zhmd/v3.8.0.md`](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/blob/main/zhmd/v3.8.0.md).
- **Example workflow**: [`example_workflows/moss t2i.json`](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/blob/main/example_workflows/moss%20t2i.json).
- **Verified checkpoints**: [ussoewwin/qwen3_4b_8b_abliterated_fp16_convrot_int8](https://huggingface.co/ussoewwin/qwen3_4b_8b_abliterated_fp16_convrot_int8).
- **Previous release**: [v3.7.9](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.7.9).
