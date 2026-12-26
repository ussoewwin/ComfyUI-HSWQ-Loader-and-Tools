<table align="center">
  <tr>
    <td align="center" bgcolor="#3478ca" width="88" height="36"><font color="#ffffff"><b>EN</b></font></td>
    <td align="center" bgcolor="#e5e7eb" width="88" height="36"><a href="https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/blob/main/zhmd/v3.8.2.md"><font color="#4b5563"><b>中文</b></font></a></td>
  </tr>
</table>

## Overview

**The HSWQ Moss-Image Prompt Enhancer can now hand caption generation to a cloud LLM through the OpenAI-compatible OpenCode Go API, selected per node with the new `llm_backend` widget; the existing local paths stay the default and unchanged.**

`llm_backend=local_clip` (default) keeps the v3.8.1 behaviour: the connected `moss_image` clip (Qwen3.5-9B) or the optional `vision_llm` expands the prompt. `llm_backend=opencode_cloud` sends the request to `https://opencode.ai/zen/go/v1/chat/completions` instead. The API key is entered in the node (`opencode_api_key`), the model id in `opencode_model` (default `deepseek-v4.1-flash`; any model id registered in OpenCode Go), and the endpoint in `opencode_base_url` (default `https://opencode.ai/zen/go/v1`).

**OpenCode Go requires `x-opencode-session` on every request.** Measured: a request without the header answers HTTP 400 with a `MissingSessionID` error. The node attaches a stable per-process session id (`comfyui-hswq-moss-` + 24 hex) automatically.

**Request shape.** The built-in 8,398-character MOSS-Image system prompt is sent as the system message; the prompt goes as the user message; an optional `image` is attached as a PNG data URI (`image/png;base64,...`, the first image of the batch). `temperature`, `top_p` and `max_tokens` (= `max_length`) are sent. `top_k`, `min_p` and `repetition_penalty` are not sent: OpenCode Go accepts them with HTTP 200, but they are outside the OpenAI-compatible contract the endpoint exposes. The caption is read from `choices[0].message.content` (reasoning models return their reasoning separately in `reasoning_content`).

**Measured on the live API (2026-12-26):** `deepseek-v4.1-flash` answers text and image input with HTTP 200 (a 64x64 solid-colour image was described accurately); `gemini-4-argon` answers image input; `beam-contributor` (free) is text-only and answers image input with HTTP 400 `invalid_request_error` ("This model supports text input only..."). The final caption is still encoded into MOSS-Image conditioning by the connected `moss_image` clip, and the `moss_image` clip check is the same as the local path. A cloud call that fails logs the exception and falls back to the original prompt (same behaviour as the local paths); a missing API key with `opencode_cloud` raises a `ValueError` instead of falling back silently.

**Which LLM ran is now logged.** The node writes one line per run:

- `LLM used: source=opencode_cloud model=<id> api_model=<model from the API response> base_url=<url> image=<yes|no> expanded=<yes|no> chars=<n> elapsed=<s>s`
- `LLM used: source=local_vision_llm vision_llm=<file> image=<yes|no> expanded=<yes|no> chars=<n> elapsed=<s>s`
- `LLM used: source=local_clip clip_class=<class> clip_name=<clip_name> image=<yes|no> expanded=<yes|no> chars=<n> elapsed=<s>s`
- `LLM used: source=none (...)` when the prompt is empty (no expansion) or the chosen backend failed and the original prompt was kept.

---

## Features

- **Optional cloud caption LLM (`llm_backend`)**: `local_clip` (default) keeps the local caption path unchanged; `opencode_cloud` uses the OpenCode Go API.
- **Node-side API key / model / endpoint widgets**: `opencode_api_key`, `opencode_model` (default `deepseek-v4.1-flash`), `opencode_base_url` (default `https://opencode.ai/zen/go/v1`).
- **`x-opencode-session` handled automatically**: a stable session id per ComfyUI process.
- **Vision input**: `image` is sent to the cloud model as a data URI; measured OK on `deepseek-v4.1-flash` and `gemini-4-argon` (text-only models return HTTP 400).
- **Caption still encoded locally**: the returned caption is tokenized and encoded by the connected `moss_image` clip, exactly like the local paths.
- **LLM source logging**: every run logs which backend/model produced the caption, with chars and elapsed time.
- **README, changelog and release notes**: English and 中文 kept in pairs; the screenshot shows the new widgets.

---

## Compatibility

- **Default unchanged**: `llm_backend=local_clip` reproduces the v3.8.1 behaviour; the local generation branches (vision_llm / CLIP LLM) are unchanged except for the added log line.
- **New widgets are appended after `vision_llm`**: the existing widget order is unchanged.
- **Cloud input**: `opencode_model=beam-contributor` is text-only (HTTP 400 on image input); choose a vision-capable model when sending an image.
- **`top_k` / `min_p` / `repetition_penalty` are not sent on the cloud path**: they are outside the OpenAI-compatible API; `temperature`, `top_p` and `max_length` apply.
- **Error behaviour**: a failed cloud call logs the exception and the original prompt is encoded (same fallback as local); a missing API key raises `ValueError`.

---

## Links

- **Changelog**: see [`changelog.md`](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/blob/main/changelog.md) (v3.8.2 entry).
- **Chinese release notes**: [`zhmd/v3.8.2.md`](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/blob/main/zhmd/v3.8.2.md).
- **Previous release**: [v3.8.1](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/v3.8.1).
