# 更新日志

<table align="center">
  <tr>
    <td align="center" bgcolor="#e5e7eb" width="88" height="36"><a href="../changelog.md"><font color="#4b5563"><b>EN</b></font></a></td>
    <td align="center" bgcolor="#d4465e" width="88" height="36"><font color="#ffffff"><b>中文</b></font></td>
  </tr>
</table>

## Version 3.9.0

- **移除**：**从 `patches/comfy_quant_int8.py` 移除共享 LoRA 与日志包装器（SDXL ConvRot INT8 全局补丁分离完成）** —— 删除 `_patch_checkpoint_loader_simple_int8_scope`、`_patch_model_patcher_lora_logs`、`_patch_lora_loader_name_context`、`_patch_loras_folder_path_name`、`_patch_load_torch_file_lora_name` 与 `_patch_load_lora_key_counts`，并删除 `apply_comfy_quant_int8_patches()` 中对应的调用与标志（432 行删除，0 行新增）。LoRA 加载与 checkpoint 加载重新使用 ComfyUI 原版函数。干净重启 ComfyUI 后的 identity snapshot 实测 `ModelPatcher.patch_weight_to_device`、`comfy.lora.load_lora`、`comfy.sd.load_lora_for_models`、`nodes.LoraLoader.load_lora`、`folder_paths.get_full_path` / `get_full_path_or_raise`、`comfy.sd.load_checkpoint_guess_config` 均为原版函数；Qwen Image W4A8、SDXL ConvRot INT8、Z-Image hybrid ConvRot NVFP4 TC 的快速验证均为与各自基线 `max_diff=0`、IDAT 完全一致。功能性共享 apply 部分（`_patch_ops_decode_and_conv`、`_patch_comfy_kitchen_int8_gemm_fallback`、`_patch_comfy_kitchen_rms_rope_fallback`、`_patch_model_patcher_dynamic_int8_lora_bake`、`_patch_load_models_gpu_int8_nunchaku_handoff`、`_patch_controllora_int8_dequant`、`_patch_lowvram_patch_float_intermediate`、`_patch_convert_old_quants`）按非 SDXL 家族需要保留。
- **修复**：**`.config` 键 LoRA 不再被计入 INT8 LoRA bake 状态的可烘焙键** —— `patches/comfy_quant_int8.py` 的 `_per_lora_bake_verdict` 在统计可烘焙键时跳过 `*.config` 键，仅含 config 键的 LoRA 返回 `N/A_CONFIG_only` 而不是 `WARN_not_baked_yet`；保存在 `nodes/qwen image convrot w4a8/comfy_quant_w4a8.py` 的重复实现 `load_lora_counted` / `load_lora_for_models_counted` 也对齐了 ComfyUI 核心（`.config` 追加到 `patch_dict` 与 `loaded_keys`、`_config_patch_attached()` 经 `ConfigurableModule` 判定、`_KEY_VER` 6 → 7）。在包装器移除前用含 52 个 `.config` 键的 LoRA 实测：`lora key not loaded` 52 / `applied_keys=0` / `SKIPPED` → `lora key not loaded` 0、`applied_keys=28 (unet=28 clip=0) | skipped_keys=24 | APPLIED`（24 个 skipped 键与核心一致），第 14.1 节中在包装器已 arm 状态下进行的 Gate D 验证（Qwen Image W4A8 加载 arm 共享 apply 后，以 Krea2 ConvRot INT8 + `LoraLoaderModelOnly` 运行）记录为 PASS。
- 查看 [发布说明 v3.9.0](v3.9.0.md)。

## Version 3.8.9

- **变更**：将 `pyproject.toml` 中的 ComfyUI Registry 显示名称更新为 `ComfyUI-HSWQ-ConvRot-INT8/Hybrid-ConvRot-W4A8/Hybrid-ConvRot-NVFP4-Loader-and-Tools`（将 W4A8/NVFP4 标记为 Hybrid），并设置原创包图标（`icon.png` / `tool.comfy.Icon`）。
- 查看 [发布说明 v3.8.9](v3.8.9.md)。

## Version 3.8.8

- **移除**：**删除残留的 SDXL fast-path 模块** —— 删除 `nodes/sdxl_convrot_int8/sdxl_convrot_fast.py`（573 行）及其在 `patches/comfy_quant_int8.py` 中的调用点（`_SDXL_FAST_MOD`、`_load_sdxl_convrot_fast()`、`_model_is_sdxl_unet()`，以及 `load_unet_hswq_weight_dtype` 中旧的仅 SDXL 模型路径 fast-path 分支）。SDXL ConvRot INT8 路径直接走专用的 UNet / checkpoint 加载函数，不再经过该已废弃的 fast-path 包装。
- **修复**：**SDXL `ModelPatcher` clone 工厂正确传递 `disable_dynamic`** —— `_reload_sdxl_int8_patcher` 和 `_reload_sdxl_int8_clip_patcher`（经 `cached_patcher_init` 注册）此前会丢弃 `ModelPatcher.clone()` 传入的 `disable_dynamic` 参数，总是以 `disable_dynamic=False` 调用 `load_checkpoint_sdxl_hswq_weight_dtype(...)` 重新加载。现在两个工厂都会把 `disable_dynamic` 传入 `load_checkpoint_sdxl_hswq_weight_dtype`（默认 `False`，并以 `bool(disable_dynamic)` 传给 `comfy.sd.load_state_dict_guess_config`），因此对非动态 `ModelPatcher` clone（例如 `SetClipHooks` 或其他 `clone(disable_dynamic=True)` 调用方）重新加载时，会保持 `disable_dynamic=True`，而不是悄悄返回 `ModelPatcherDynamic`。普通加载（`disable_dynamic=False`）的默认行为不变。
- 查看 [发布说明 v3.8.8](v3.8.8.md)。

## Version 3.8.7

- 修复：**`ModelPatcher` 备份恢复增加对陈旧 `torch.compile` `_orig_mod` 键的防护** —— 当 `torch.compile`（例如逐块编译包装器）把子模块替换为 `OptimizedModule` 的同时 `ModelPatcherDynamic`（或 `ModelPatcher`）登记了备份条目时，`self.backup` 中会记录类似 `diffusion_model.layers.0._orig_mod.feed_forward.w1.weight` 的路径。离开 `apply_model` 后包装器已被移除，原生 `restore_loaded_backups()` / `unpatch_model` 解析这些键时会抛出 `AttributeError`。新增 `patches/model_patcher_backup_key_guard.py`（由 `__init__.py` 安装），包装 `ModelPatcherDynamic.restore_loaded_backups` 和 `ModelPatcher.unpatch_model`（`unpatch_weights=True` 时）：在原生恢复逻辑执行前，只把包含 `_orig_mod` 且无法通过 `comfy.utils.resolve_attr` 解析的备份键作为候选，并且仅当去掉 `_orig_mod` 后的等价路径能在当前模型树上解析（指向完全相同的参数或缓冲区对象）时才迁移键名。键名迁移会输出日志（`[HSWQ BackupKeyGuard] normalized N stale _orig_mod backup keys before restore`）；torch.compile 包装器、补丁与 LoRA 逻辑均不受影响。生产日志实测单次正常归一化 264 个陈旧键，卸载无报错。
- 新增：**Nunchaku Z-Image CPU offload 守卫（不关闭 offload）** —— Nunchaku 的 `SVDQW4A4Linear` 被附加了 `comfy_cast_weights` 属性，使 `ModelPatcher` 在 `lowvram` 部分加载时把这些层放到 CPU 上卸载；但 Nunchaku 的 Linear forward（`quantize` / `forward_quant`）以及 `fused_qkv_norm_rotary` 会把 `qweight`、`wscales`、`proj_down`、`proj_up` 以及 `q_norm.weight` / `k_norm.weight` 直接交给 CUDA 内核，绕过 ComfyUI 的 `comfy.ops.cast_bias_weight` / `RMSNorm.forward` 搬运路径，导致留在 CPU 上的权重无法送达 GPU。新增 `patches/zimage_nunchaku_offload_support.py`（由 `__init__.py` 通过 `install_zimage_svdq_cpu_offload_support()` 安装，挂钩 `mm.load_models_gpu` 并扫描 `models.zimage` 模块），只包装 `ComfyNunchakuZImageAttention` 和 `ComfyNunchakuZImageFeedForward` 这 **2 个类** 的 `forward`：对设备与输入张量不一致的参数和缓冲区，仅在 `forward` 执行期间临时绑定到输入设备上的新副本，并在 `finally` 中精确恢复为**原来的同一个 Parameter / Buffer 对象**。保留原对象使其 `data_ptr()` 不变，从而与 ComfyUI 的 `PINNED_MEMORY` 登记及 `unpin_memory` 保持一致；当所有权重都已在输入设备上（全量加载）时不做任何绑定修改，也不改动 `ModelPatcher` 的部分加载逻辑、`lowvram_model_memory`、CPU offload 设置或 `torch.compile` 设置。安装异常通过 `logger.exception` 记录，不中断启动。
- 修复：**Z-Image offload 守卫覆盖残留的旧 forward 包装器（`_WRAP_VERSION = 3`）** —— 此前 `_wrap_forward` 只要看到 `_CLASS_FLAG` 就跳过，因此服务器启动早期加载进内存、挂在 `ComfyNunchakuZImageAttention.forward` / `ComfyNunchakuZImageFeedForward.forward` 上的旧版 `forward_with_offload_guard` 永远不会被替换。其中一个旧版在 `forward` 前后执行 `t.data = t.data.to(device=...)` 进行数据存储搬运并在结束后拷回新分配的 CPU 内存，导致每次调用后 `q_norm.weight` / `k_norm.weight` 的 `data_ptr()` 都发生变化，引发 `unpin_memory` 报告 `Tried to unpin tensor not pinned by ComfyUI`（实测 `NunchakuZImageDiTLoader` 的 `svdq-fp4_r128-z-image-turbo.safetensors` 每次运行出现 7〜23 条警告，且所有失败键均为 `cur_ptr != pin ptr`，同时原 pin 登记残留）。现在 `_wrap_forward` 改为检查 `_hswq_zimage_offload_wrap_version` 是否等于 `_WRAP_VERSION = 3`，并通过 `_unwrap_original_forward` 沿 `_hswq_original_forward` 回溯到底层原始 `forward` 后再应用 v3 守卫（幂等，不会重复嵌套包装）。在本机生产 ComfyUI（0.50.0、PyTorch 2.16.0+cu135、RTX 5060 Ti）上经 ComfyUI MCP 实测：应用修复后，以及用更新后的文件完整重启服务器后，无论是重复的模型单跑测试（含 `clear_vram` 卸载），还是完整双模型工作流（NVFP4 + TorchCompile + CPU offload model patch + LoRA 之后接 nunchaku SVDQ Z-Image 与 VAE 解码 / Purge VRAM），均以 `success` 完成，`Tried to unpin tensor not pinned by ComfyUI` 警告为 **0** 条。
- 查看 [发布说明 v3.8.7](v3.8.7.md)。

## Version 3.8.6

- 修复：**旧式非 zip pickle 格式的 upscale 模型恢复可加载 —— PyTorch 2.16 的 weights_only 强制拒绝 4x-UltraSharp.pth 等旧 .pth 文件** —— `comfy.utils.load_torch_file` 对所有非 safetensors 文件强制 `torch.load(weights_only=True)`，在 PyTorch 2.16 上该设置会以 `UnpicklingError: Cannot use weights_only=True with a checkpoint that is not in the zipfile format` 拒绝 PyTorch 1.6 之前的非 zip pickle 格式 checkpoint，导致此前一直可正常加载的 upscale 模型在 stock `UpscaleModelLoader` 中突然失败。新增 `patches/upscale_pth_compat.py`（由 `__init__.py` 安装）恢复旧行为，范围严格限定：仅对位于 `upscale_models` 目录下的非 safetensors 文件生效 —— checkpoint、LoRA、CLIP、VAE 及所有 `.safetensors` 加载完全不受影响。总是先以不变参数原样调用原加载器；仅当该次调用因 weights_only 报错被拒绝时，才以 `torch.load(..., weights_only=False)` 重试一次，并按核心加载器相同的单键 `state_dict` 展开处理，每次重试都会输出日志（`[HSWQ UpscaleCompat] ...`）。本机生产 ComfyUI 实测：`4x-UltraSharp.pth`、`4x_NMKD-Siax_200k.pth`、`4x_NMKD-Superscale-SP_178000_G.pth`、`8xNMKDSuperscale_150000G.pt`（旧式非 zip）与 `4x-ClearRealityV1.pth`（zip）全部经 stock `UpscaleModelLoader` + `ImageUpscaleWithModel` 加载并以预期输出尺寸成功 upscale。
- 查看 [发布说明 v3.8.6](v3.8.6.md)。

## Version 3.8.5

- 移除：**删除已废止的 Krea2 ConvRot INT8 专用模块，普通 DiT ConvRot INT8 改走 ComfyUI stock 加载路径** —— 删除整个 `nodes/krea2_convrot_int8/` 目录（4 个文件：`__init__.py`、`comfy_quant_int8_krea2.py`、`int8_forward.py`、`int8_lora_bake.py`）。在 `patches/comfy_quant_int8.py` 中，`load_unet_hswq_weight_dtype` 的普通 `int8_tensorwise` + `convrot`（仅 BF16/FP16 保护的 Linear、无 Conv2d）分支不再调用 Krea2 专用的 `apply_comfy_quant_int8_patches`、LoRA bake/forward 钩子和 `_hswq_krea2_int8_pack` 标签，也不再运行 Z-Image 污染剥离；改为在 `_stock_int8_unet_load_scope()` 内通过 `comfy.sd.load_diffusion_model` 加载，在 stock `mixed_precision_ops` 上运行并使用 stock LoRA。同时从 `patches/hswq_purge_rearm.py` 移除 `krea2_int8` / `krea2_bake_flag` 家族条目，并清理 Flux1 与 Qwen W4A8 forward 模块 docstring 中指向已废止模块的引用。
- 修复：**普通 ConvRot INT8（Krea2 / MOSS-Image）的文本编码器与 DiT 推理与全局 INT8 patch 隔离** —— 实测确定的原因：全局 comfy_kitchen INT8 GEMM fallback patch 把 CPU 上的 `int8_tensorwise` Linear 从原生 `int8_linear` 切换到 float `F.linear`，改变了在 `device="cpu"` 上运行的文本编码器的 conditioning；带 LoRA 时 `CastBiasWeightContext` 走到被包装的 `dequantize()`，且全局 `ModelPatcherDynamic.load` 的 INT8 bake 包装器把 stock LoRA 转入了 requant 烘焙。修复方式（作用域内隔离，绝不剥离他方 wrapper）：`_capture_stock_comfy_kitchen_int8()` 在包装前保存未包装的 comfy_kitchen `int8_linear`、`TensorWiseINT8Layout.dequantize` / `dequantize_embedding` 以及 `_LAYOUT_DISPATCH_TABLE` 条目，`_stock_plain_int8_ck_scope()` 仅在作用域内替换为它们，并在 `finally` 中精确恢复为进入前的同一对象。只有 `clip_type` 为 `KREA2` 或 `MOSS_IMAGE` 的 `load_clip` 结果会在 `cond_stage_model` 上打标签，并在该作用域内执行 `CLIP.encode_from_tokens_scheduled`（不改变设备或 offload 位置）。只有带 `_hswq_stock_plain_int8` 标签的普通 INT8 模型在作用域内运行 `base_model.apply_model`，并被全局 Dynamic LoRA-bake 包装器跳过，让 stock `weight_lowvram_function` LoRA 直接执行。在本机 ComfyUI 上经 MCP 实测（全程无 purge/peel）：先运行 Qwen W4A8、Flux1 W4A8 或 Z-Image NVFP4 并清空缓存后，Krea2 的 5 种加载模式（无 LoRA、`LoraLoaderModelOnly`、`LoraLoader`、MOSS 无 LoRA、MOSS 带 LoRA）全部与干净启动基线图像 `max_diff=0` 一致；在 Qwen W4A8 已激活状态下对 Krea2 进行 25-seed 对比，无 LoRA 与带 LoRA 均为 25/25 seed 与干净基线像素完全一致（`max_diff=0`）；SDXL ConvRot INT8 输出同样保持 `max_diff=0` 不受影响。
- 修复：**普通 ConvRot INT8 在 DisTorch2 上同时实现 CPU 卸载与可用 LoRA** —— `load_unet_hswq_weight_dtype` 与 INT8 `load_unet` 分发新增 `disable_dynamic` 参数（仅传给普通 INT8 加载分支），`HSWQUNetLoaderDisTorch2` 对普通 ConvRot INT8 包只加载一次非动态 `ModelPatcher`（强制 `disable_dynamic=True`，忽略 `hswq_bake`），使 DisTorch2 的块配置在 stock `mixed_precision_ops` LoRA 下真正运行，而不再像在 DynamicVRAM 下那样被跳过。在 `distorch/distorch_2.py` 中，`calculate_safetensor_vvram_allocation` 对带 `_hswq_stock_plain_int8` 标记模型的 QuantizedTensor 权重按实际驻留字节数（`qdata` + `scale`）计算，而不再用逻辑上的 `numel() * element_size()`，把 Krea2 包的模型体积从虚高的 23.88 GB 修正为实际 12.92 GB，避免模型被 GPU 配额全部吞掉而 CPU 分到 0 层。本机实测：Krea2 在 `virtual_vram_gb=8.0` 下把 **149 层 / 8,155.21 MB（61.6%）** 配置到 CPU、112 层留在 `cuda:0`，LoRA 强度 `0.0`、`0.5`、`1.0` 均产出各不相同且干净的图像（已目检）；MOSS 在 `virtual_vram_gb=3.0` 下把 **113 层 / 3,066.52 MB（56.8%）** 配置到 CPU，LoRA 正常生效。
- 修复：**DisTorch2 对 HSWQ 混合包（Z Image NVFP4 TC、Qwen Image 与 Flux1 W4A8）支持 CPU 卸载与 LoRA** —— 此前 `hswq_bake=ON` 会让混合包走 `patcher.clone(disable_dynamic=True)`，经 `cached_patcher_init` 在家族加载作用域之外重建模型并丢失 `_distorch_v2_meta`：DisTorch 配置被完全跳过（日志中只有 GPU 上的 `Standard model ...GB`），且 Z-Image NVFP4 即使不带 LoRA 也输出纯噪声。现在在 `hswq_bake=ON` 时跳过 `clone`，直接在各家族加载函数内以非动态方式只加载一次（Qwen / Flux1 走 `load_unet_w4a8_weight_dtype`，Z Image 走 `zi_nvfp4_local_load_scope` 内的 `load_unet_nvfp4_weight_dtype`），并由各 dispatch 包装器向下传递 `disable_dynamic`。由于 DisTorch2 的 `partially_load` 不经过 `ModelPatcher.load` 和 `ON_LOAD`，各家族加载函数只在自己模型的 `BaseModel` 上注册一个放置前钩子（不修改任何全局包装器），通过 `distorch_2.py` 中的 `_hswq_distorch2_pre_load_hooks` 在块放置前把混合包的 LoRA 转成 factorised residual，因此 4-bit 打包权重不会被改写；切换 `ModelPatcher` 时会清理残留残差（W4A8 bake 另用 weakref 记录生成当前残差的 patcher，使既有 `mm.load_models_gpu` bake 钩子与节点钩子不会互相抹掉对方的残差）。混合包的 CPU/GPU 配额按 `state_dict()` 字节数计算，与实际块大小一致。`hswq_bake=OFF` 保持 DynamicVRAM（`ModelPatcherDynamic`），此时不运行 DisTorch2 块配置。本机 ComfyUI 实测（`hswq_bake=ON`，`weight_dtype` 显式指定或 `default` 自动检测均已验证）：Z Image NVFP4（TC）在 `virtual_vram_gb=3.0` 下 **136 层 / 3,048.95 MB（66.2%）** 配置到 CPU；Qwen Image W4A8 在 `8.0` 下 **496 层 / 8,187.34 MB（60.5%）** 配置到 CPU（全部 600 层 W4A8 残差执行，`residual_hits=24000`）；Flux1 W4A8 在 `5.0` 下 **200 层 / 5,119.84 MB（59.7%）** 配置到 CPU —— 三者均产出带 LoRA 效果且经目检干净的图像，移除 LoRA 后恢复为与加载 LoRA 前基线 `max_diff=0` 完全一致的图像。范围限制：SD1.5 / SDXL 含 Conv2d 的 INT8 包与非量化 BF16 / FP16 UNet 不在本节点支持范围内（分别使用 HSWQ Checkpoint Loader 或上游 ComfyUI-MultiGPU 的 DisTorch2）；Z Image NVFP4 验证范围为 TC 路径（不含 parity）；`expert_mode_allocations` 尚未测试。
- 修复：**HSWQ Torch Compile 在 DynamicVRAM 下运行 MOSS-Image / 普通 ConvRot INT8 时首次编译崩溃（无论是否使用 EasyCache）** —— 实测确定的原因：在 `compile_scope="whole_model"` 下，`torch.compile(diffusion_model)` 会把 DynamicVRAM 的权重 cast 辅助函数（VBAR 路径的 `comfy.ops.cast_modules_with_vbar` 与 `resolve_cast_module_with_vbar`，以及 `cast_to_gathered` / 文件切片读取 `read_tensor_file_slice_into`）和预取/显存分配图辅助函数（`prefetch_queue_pop`、`malloc_graph_begin`/`end`、`make_prefetch_queue`）一并追踪进编译图。在进程启动后的首个任务中（权重仍需从文件切片读入共享 cast 缓冲区时），`read_tensor_file_slice_into` 达到 `recompile_limit (64)`，AOTAutograd 在 `merge_view_inputs` 抛出 `AssertionError: aot_autograd() does not yet handle input mutations on views with different dtypes.`（不同 dtype 的共享缓冲视图被 `copy_` 写入）。由于 `HSWQSampler` 捕获异常并返回 fallback latent，日志上的运行状态会显示 `status=success`，但实际解码出的是噪声。MOSS 上启用 EasyCache 时，`MOSSImage.forward` 的 DIFFUSION_MODEL 包装链还会因 `Tensor.item()` 在 `[0/0]` 触发 Graph break。修复（仅修改 `nodes/hswq_torch_compile.py`，保持 DynamicVRAM 生效 —— 不强制 `disable_dynamic=True`）：(a) `_apply_cast_eager_scope_wrapper` 仅在此模型上注册一个 `APPLY_MODEL` 包装器，只在该模型的运行期间把上述 8 个 cast/预取函数临时替换为已缓存复用的 `torch._dynamo.disable(...)` 包装器，并在 `finally` 中精确恢复为原来的同一函数对象（算术和副作用完全不变，绝不留下永久性全局 patch）；(b) `_apply_moss_whole_model_compile`（仅在 `compile_scope == "whole_model"` 且实例为 `MOSSImage` 时使用）只编译 `MOSSImage._forward` 而不是 `MOSSImage.forward`，使包装器逻辑（EasyCache 等）保持在 eager 状态执行，而只编译模型的前向计算本体；非 MOSS 的 `whole_model` 和全部 `per_block` 路径仍使用原生 `set_torch_compile_wrapper`。在本机生产 ComfyUI 上经 ComfyUI MCP 实测：修复前，重启后的首个任务每次都稳定复现该失败（启用 EasyCache：69.90 s 时 `recompile_limit` + `AssertionError`；不启用 EasyCache：66.73 s 时同样抛出 `AssertionError`）。修复并再次 Manager reboot 后，在重启后的首个任务中投入完全相同的配置（Moody-Vivid-Mix ConvRot INT8、3 个 LoRA、EasyCache、Flash Attention 2、`whole_model`、3.5 MP `VAEEncode` img2img、`denoise=0.75`、30 步），**30/30 步全部跑完，总耗时 141.71 s**（采样约 71 s；`EasyCache - skipped 16/30 steps`，Graph break 0 次、recompile-limit 警告 0 次、异常 0 次），输出干净精细的图像；紧接着运行未使用编译节点的 Krea2 ConvRot INT8 + LoRA 也完全正常（`success`，35.1 s），证明其他家族未受影响；`per_block` 编译（42 个键）同样正常通过（33.27 s）。
- 查看 [发布说明 v3.8.5](v3.8.5.md)。

## Version 3.8.4

- 修复：**SDXL ConvRot INT8 checkpoint 加载器与全局 INT8 monkey-patch 分离** —— 加载 SDXL ConvRot INT8 包时不再调用共享的 `apply_comfy_quant_int8_patches()`，也不再改写 `comfy.ops.mixed_precision_ops`。`patches/comfy_quant_int8.py` 中的 SDXL 分支在本地构建 stock `MixedPrecisionOps` 并通过 `custom_operations` 传入（CLIP 算子则经 `te_model_options["custom_operations"]` 传入），在本地解析未包装的 stock 算子，因此其他家族（如 Z-Image NVFP4）遗留的全局 wrapper 不会被调用。4D 量化 Conv2d 层改由新增专用模块 `nodes/sdxl_convrot_int8/sdxl_conv2d_ops.py`（`SDXLQuantizedConv2d` 经由 `CastBiasWeightContext` 取权重，配合专用 4D layout `SDXLConvRot4DInt8Layout`，使 `dequantize()` / `quantize()` 与原始基底 ConvRot 旋转保持对称，含 LoRA requant 回写）执行。在测试用的 590 层包（583 个 INT8 Linear + 7 个 INT8 Conv2d）上实测：25-seed 轨迹门通过（1024x1024、steps 25、cfg 7.0、dpmpp_2m/karras：mean final cosine 0.95151、bifurcated 0/25），且在 Z-Image NVFP4、Krea2、MOSS、SD1.5、Flux1 W4A8、Model Patch 等模型运行后再运行 SDXL，输出与基线图像 `max_diff=0` 完全一致。
- 改进：**移除导入时（import-time）的 INT8 patch 注册** —— 导入扩展时不再在 import 阶段注册 comfy_kitchen 的 INT8 GEMM fallback patch，也不再包装 `CheckpointLoaderSimple` / `load_checkpoint_guess_config`（`install_int8_option_dispatch()` 内也不再调用 INT8 GEMM fallback 的安装函数）。删除已不再使用的 `patches/clip_int8_gemm/` 包（`__init__.py` 与 `arm.py`）。Blackwell `rms_rope` 安全防护（防止 sm_120 上 `std::abort`）以及各家族专用的 patch（SAM3、NVFP4/W4A8 分发、ControlNet / ControlLora、VAE None guard、USDU 等）保持不变。
- 移除：**删除已废止的 SDXL ConvRot NVFP4 残留代码与引用** —— 先移除 `HSWQCheckpointLoader` 上残留的 `install_nvfp4_option_dispatch` 包装器（该包装器会把 `ConvRot NVFP4` 及 `default` 的 NVFP4 包路由到已废止的 SDXL NVFP4 加载器），随后删除整个 `nodes/sdxl_convrot_nvfp4/` 目录（8 个文件）并清理所有引用：prestartup 指向 `comfy_quant_nvfp4` 的字符串桥接 hook、Z-Image `load_unet.py` 的桥接函数、`hswq_purge_rearm.py` 中的 `sdxl_nvfp4_product` gate 与 layer 条目，以及 `patches/comfy_quant_int8.py` 中 Krea2/DiT 清理路径对该目录的 import（改为直接调用 Z-Image 侧函数，在 Z-Image NVFP4 运行后实测 `max_diff=0` 无变化）。Z-Image ConvRot NVFP4（UNet 加载器上的 `weight_dtype` = `"Z Image ConvRot NVFP4"`）不受影响。
- 修复：**Z-Image ConvRot NVFP4 在其他家族运行后不再崩坏或产生微差（重复加载 `max_diff=0`）** —— 此前在 Krea2 INT8 之后加载 Z-Image NVFP4 UNet 会出现纯噪声，原因是 Krea2 的全局 `mixed_precision_ops` wrapper（其 `forward_int8` 带有 `_hswq_nvfp4_full_forward` 标记）留在 `_orig_mp` 内，阻止了 NVFP4 TC (W4A4) 的 `Linear.forward` 安装；此外 `apply_comfy_quant_int8_patches()` 会把 comfy_kitchen 的 `int8_linear` GEMM fallback patch 留在全局，使 CPU 上的 INT8 计算（`device="cpu"` 的 Z-Image 文本编码器）切换到 float `F.linear` fallback，导致后续重复加载产生细微偏差。现在 ZI NVFP4 在本地作用域（新增 `nodes/zimage_convrot_nvfp4/zi_local_load.py` 的 `zi_nvfp4_local_load_scope`）内加载：解析未包装的 stock `mixed_precision_ops` / `_load_quantized_module` / `model_detection` 函数，在本地构建 ZI 专用算子（TC forward 或 parity forward），仅启用 Blackwell `rms_rope` 安全防护（不安装全局 INT8 GEMM patch），并在 `finally` 中把所有替换过的全局属性精确恢复为进入作用域前的同一对象（不剥离其他家族的 wrapper）。LoRA bake 改为通过按实例注册的 `CallbacksMP.ON_LOAD` 回调执行（`model.clone()` 会继承该回调），不再包装全局 `ModelPatcherDynamic.load` / `ModelPatcher.load` / `mm.load_models_gpu`。在本机 ComfyUI 上经 MCP 实测（全程无任何 purge/peel）：MOSS 或 SDXL 之后运行 ZI NVFP4（首次 ZI）、ZI NVFP4 -> SDXL INT8 -> ZI NVFP4（第 2 次 ZI 加载）、ZI NVFP4 -> MOSS -> ZI NVFP4（第 3 次 ZI 加载），以及带 LoRA 的 ZI 后接不带 LoRA 的 ZI，全部与干净启动的基线图像 `max_diff=0` 完全一致，LoRA 运行时的 bake 与残差应用也正常执行。
- 查看 [发布说明 v3.8.4](v3.8.4.md)。

## Version 3.8.3

- 修复：**SD1.5 ConvRot INT8 运行时已与全局 monkey-patch 隔离** —— 加载 SD1.5 ConvRot INT8 包时不再写入共享的 `comfy` 状态。SD1.5 专用加载器不再调用 `apply_comfy_quant_int8_patches()`，也不改写 `comfy.ops.mixed_precision_ops`：模型与 CLIP 由其自行构建（经 `comfy.model_detection`、`comfy.model_config`、`comfy.sd.CLIP`），通过 `custom_operations` 传入专用算子类，并使用 `SD15ModelPatcher` 与按实例替换的 `_SD15LowVramPatch`，共享的 `LowVramPatch` 不被修改。`nodes/sd1.5 int8/comfy_quant_int8.py` 中的旧全局 `_patch_*` 函数已删除（约 2,920 → 1,650 行），显式选择 `SD1.5 ConvRot INT8` 时直接进入 SD1.5 专用加载器。HSWQ Checkpoint Loader 的 `weight_dtype` 列表删除了 `default`（选项现为 `SDXL ConvRot INT8` 与 `SD1.5 ConvRot INT8`），堵住了进入 SDXL 辅助路径的自动分流。实测：16 个受监视全局函数的变更数为 0（其他包的 wrapper 原样保留）；25-seed 轨迹与修改前加载器一致（无 LoRA：mean 1.00000000 / min 0.99999976；带 LoRA：mean 0.99999999 / min 0.99999988；bifurcated 0/25）。
- 修复：**int8_tensorwise ControlNet 现在经原生混合精度算子加载，不再把裸 INT8 码强转为 float16** —— 此前 stock `ControlNetLoader` 会把量化 ControlNet 直接交给 `load_controlnet`，其中将裸 int8 码（±127）强转为 float16，ConvRot INT8 ControlNet 因此以错误数据加载。现在通过 safetensors 头部检查识别「纯 int8_tensorwise 的 ldm UNet ControlNet 文件」（存在 `input_blocks` 与 `zero_convs`，且 `_quantization_metadata` 的 layers 全部为 `int8_tensorwise`；非量化、FLUX、Qwen、NVFP4、fp8 等文件一律返回 False），并路由到专用加载器：带 metadata 读入文件、执行 `convert_old_quants`，再以 `custom_operations = mixed_precision_ops(...)` 经 `load_controlnet_state_dict` 加载，由原生混合精度算子解码 int8 权重。其余所有 ControlNet 文件原样委托给原 `load_controlnet`，行为不变。
- 修复：**SD1.5 CUDA graph 执行器在 ComfyUI 0.50 默认的 cudaMallocAsync 分配器下不再原生崩溃，且图可在权重移动与任意 latent 尺寸下存活** —— 捕获路径上的三处缺陷，均表现为采样中的原生崩溃（c10 `warn_or_error_on_sync` 的 `Windows fatal exception`）。（1）捕获内部创建的 tensor 存活到了 `capture_end()`：cudaMallocAsync 下捕获期间的每次分配都会成为图的分配节点，`capture_end()` 时仍存活的 tensor 在图中没有对应的释放节点，之后访问即崩溃。现在改为向捕获前分配的输出缓冲拷贝输出、所有捕获内 tensor 在 `capture_end()` 前释放，用保留的单一捕获流以手动 `capture_begin(capture_error_mode="relaxed")` 捕获（`torch.cuda.graph` 的 `__enter__` 会调用 `empty_cache()`，在 cudaMallocAsync 下会裁剪支撑更早图的池块），并在捕获后立即回放一次（捕获期间分配的显存仅在回放后有效）。（2）权重移动（offload / reload）会改变被捕获图依赖的 data pointer：现在以全部受追踪参数（含 `QuantizedTensor` 的 `_qdata` 与 scale 指针）的 data-pointer 指纹作为图的键，指纹变化即作废图，捕获期间让权重原位驻留；`transformer_options` 中的 tensor 暂存进捕获自有缓冲并在每次调用时拷贝。（3）原 latent 尺寸上限（`_MAX_CAPTURE_LATENT_SIDE`）会让超过 1024 的 latent 快速报错停止：现改为以含 latent 形状的完整输入签名作为图的键，任意 latent 形状各自成图、无尺寸限制。实测：live 运行中 16/16 与 20/20 连续 CUDA graph 运行 0 错误，且已验证 graph 路径快于 eager。
- 查看 [发布说明 v3.8.3](v3.8.3.md)。

## Version 3.8.2

- 新增：**Moss-Image Prompt Enhancer 的 OpenCode Go 云端 LLM 后端** —— 新增 `llm_backend` 控件选择描述生成器：`local_clip`（默认，原有本地通路保持不变）或 `opencode_cloud`，后者调用 OpenAI 兼容的 OpenCode Go API（`/chat/completions`）。API key 在节点内输入（`opencode_api_key`），模型 ID 在 `opencode_model`（默认 `deepseek-v4.1-flash`），端点地址在 `opencode_base_url`（默认 `https://opencode.ai/zen/go/v1`）；OpenCode Go 会拒绝缺少该请求头的请求，因此 `x-opencode-session` 由节点自动附加。请求发送内置 system prompt、temperature / top_p / max_tokens，以及可选的 `image`（data URI）；返回的描述仍由连接的 `moss_image` clip 编码。在实时 API 上实测：`deepseek-v4.1-flash` 支持文本与图像输入，`beam-contributor`（免费）仅支持文本，图像输入返回 HTTP 400。节点还会输出所用 LLM 的日志（`LLM used: source=opencode_cloud / local_vision_llm / local_clip / none`，含模型名、字符数与耗时）。
- 查看 [发布说明 v3.8.2](v3.8.2.md)。

## Version 3.8.1

- 修复：**HSWQ Torch Compile 节点的 torch.compile 在 MOSS-Image ConvRot INT8 包上不再产生精度偏差或原生崩溃** —— 编译路径上的两个缺陷。（1）dynamo 会追踪进 `comfy_kitchen.int8_linear` 与 `comfy.ops.linear_input_act`。融合的 situ + 在线旋转 INT8 GEMM 通过 `__dlpack__` 把 tensor 交给 nanobind 内核，无法在 FakeTensor 上运行，因此追踪要么以 `Cannot access data pointer` 报错收场，要么产生与 eager 不同的编译输出（在 Block 0 `ffn_down` 的 `situ` GEMM 上实测：`rel_l2=1.368`，两个入口改为 opaque 后为 `0.0`）。现在两者都对 dynamo 标记为 opaque：GEMM 以真实 tensor 走 eager，其余部分保持编译。（2）whole_model 编译会让第一个 block 运行在 comfy-aimdo 的分配记录区域内（`malloc_graph_begin` 加逐 block 的 `prefetch_queue_pop`），编译器自身的分配会进入记录图，进程在第一块 USDU tile 上原生崩溃（`Windows fatal exception: code 0x80000003`，位于 `StorageImpl::~StorageImpl` 经 `c10::cuda::warn_or_error_on_sync`）。节点现在仅在编译后的模型调用期间关闭 ComfyUI 的分配图（在 APPLY_MODEL wrapper 内翻转 `args.disable_comfy_compiler`，`finally` 中还原），记录区域不再看到编译器的分配，未编译的模型保持原配置不变。新增 `compile_scope` 控件（`per_block` / `whole_model`，追加在末尾以保持已保存 workflow 的控件顺序）选择 torch.compile 作用到哪些模块。在 Moody-Moss-Mix ConvRot INT8 包（inductor、max-autotune-no-cudagraphs、whole_model）的完整多 tile USDU 运行上实测：编译正常应用，全部 tile 完成，原生崩溃不再出现。
- 查看 [发布说明 v3.8.1](v3.8.1.md)。

## Version 3.8.0

- 修复：**MOSS-Image 提示词增强节点现在也能在 Instruct checkpoint 上扩展提示词，且 CLIP INT8 GEMM 会等待权重驻留** —— 同一路径上的两个缺陷。（1）节点此前始终前置已闭合的 `<think>` 回合。Thinking checkpoint 需要它才能立即作答，但 Instruct checkpoint 会把该回合当作正文：在 Instruct 包上实测，生成在 `user` 之后即结束（4 个 token，立刻输出结束 token），耗尽整个 `max_length` 预算并原样返回请求，因而没有产出任何提示词。节点现在先尝试已闭合回合，若结果不是真正成文的提示词，则改用普通 assistant 回合重试，并保留可用的一次；Thinking 路径保持不变。（2）`patches/clip_int8_gemm/arm.py` 直接读取 `self.weight`，没有经过 `CastBiasWeightContext`，因此仍卸载在主机上的权重会直接进入 `int8_linear`，而其中的 `weight.to(device=...)` 属于主机到设备的拷贝。在 CUDA graph 捕获期间该拷贝会被拒绝（`Cannot copy between CPU and CUDA tensors during CUDA graph capture unless the CPU tensor is pinned`），导致文本生成直接失败。现在仅当权重已位于计算设备上时才使用 INT8 GEMM，否则走 stock 路径，让权重经由加载器的流搬入。在两个已公开的 checkpoint（Thinking 与 Instruct ConvRot INT8）上实测：增强节点返回完整提示词，残差 GEMM 完成且不再出现捕获错误。README 已写明两种模型、已验证的 checkpoint，以及图像解析必须使用视觉语言模型。
- 查看 [发布说明 v3.8.0](v3.8.0.md)。

## Version 3.7.9

- 新增：**HSWQ UNet Loader 上的 QwenImage ConvRot W4A8** —— 新的 `QwenImage ConvRot W4A8` weight_dtype（也可经 `default` 自动检测到达，分发顺序 INT8 → NVFP4 → W4A8），面向由 `asym_w4a8_int8` 层加 `int8_tensorwise` 保护层构成的 Qwen Image 混合包。打包布局与残差机制与 Flux1 相同：打包后的 4-bit 权重不会被改写，INT8 保护层走 requant 化的 LoRA bake，每个 W4A8 层把 LoRA delta 作为 factorised residual 加在 stock grouped-int8 GEMM 之后。Qwen Image 包不含 Conv2d，且形状关键的嵌入层权重不在打包范围内，因此加载器只对 `img_in.weight` 做形状校验（该键是 ComfyUI 的 Qwen Image 检测器读取 `in_channels` 的依据）；若某个包把该键也打包了，则明确报错停止。Qwen 包（`nodes/qwen image convrot w4a8/`）与 Flux1 包完全分离（独立权重类型名、独立模块标签、无共享状态），残差计数器在每次加载时清零，`EVIDENCE` 行始终报告当前运行的覆盖（`terms_set` / `residual_layers` / `residual_hits`）。已在真实 HSWQ 包上用 DisTorch2 加载器实测：legacy `ModelPatcher` 放置、部分加载、bake 与残差统计与普通加载器路径一致。
- 查看 [发布说明 v3.7.9](v3.7.9.md)。

## Version 3.7.8

- 改进：**包名称现在同时标出三种 ConvRot 层级** —— Registry 显示名称与包描述（`pyproject.toml`）、以及 README 标题（英文 + 中文），现在为 `ComfyUI-HSWQ-ConvRot-INT8/ConvRot-W4A8/ConvRot-NVFP4-Loader-and-Tools` / 加入 Flux1 Hybrid ConvRot W4A8 加载器。仅名称变更：节点类、`weight_dtype` 选项、文件名与加载行为均不变，未触碰任何代码。
- 查看 [发布说明 v3.7.8](v3.7.8.md)。

## Version 3.7.7

- 修复：**ComfyUI v0.46.0 上的 DisTorch2 —— 补丁后的 `load_models_gpu` 不再报 `ImportError: cannot import name 'lowvram_available'`** —— ComfyUI v0.46.0 从 `comfy.model_management` 中删除了 `lowvram_available` 模块全局变量（directml 移除，`c5751c81ab`），因此 `distorch/distorch_2.py` 第 50 行的 `from comfy.model_management import ... lowvram_available ...` 在每次 DisTorch2 加载时都失败。补丁现在通过一个小的兼容助手读取该全局变量：存在时（ComfyUI <= 0.45.x）沿用旧值，不存在时（v0.46.0+）返回 `True` —— 这正是 v0.46.0 自身改写后的条件 `(vram_set_state == LOW_VRAM or NORMAL_VRAM) and not force_full_load` 的语义。两条 ComfyUI 线上行为均不变；仅改动 `distorch/distorch_2.py`（一个模块级助手、import 行、以及引用该全局变量的那一个 `if`）。
- 查看 [发布说明 v3.7.7](v3.7.7.md)。

## Version 3.7.6

- 新增：**HSWQ UNet Loader 上的 Flux1 ConvRot W4A8** -- 新的 `Flux1 ConvRot W4A8` weight_dtype（也可经 `default` 自动检测到达，分发顺序 INT8 → NVFP4 → W4A8），面向由 170 个 `asym_w4a8_int8` 层加 144 个 `int8_tensorwise` 保护层构成的 Flux1 混合包。打包后的 4-bit 权重不会被改写：INT8 保护层走 requant 化的 LoRA bake，每个 W4A8 层把 LoRA delta 作为 factorised residual 加在 stock grouped-int8 GEMM 之后。加载器先装载 INT8 栈、再装载 W4A8 栈（带保护层的混合包不会被 INT8 栈抢走），重复装载始终只得到一组 INT8+W4A8（不再嵌套），残差执行以 `EVIDENCE` 行输出（首次命中、每 500 次、以及结束时的统计：`terms_set` / `residual_layers` / `residual_hits`）。已在真实包 `F1D_unlockV3_hswq_r170_hybid_convrot_w4a8.safetensors` 上实测：`baked 170 W4A8 layers as residuals (skipped non-W4A8 keys=144)`、`terms_set=170`、INT8 侧 `total=144 requant=144 int8_round=0 shape_skip=0`、`residual_layers=170` / `residual_hits=1700`（170 层 × 16 step 中 EasyCache 跳过 6 后的 10 个有效 step）。
- 查看 [发布说明 v3.7.6](v3.7.6.md)。

## Version 3.7.5

- 修复：**HSWQ fast-disk guard —— 改为在 ComfyUI 的提前导入检查之后装载，启动时不再报「Torch already imported」** —— 原先前置启动脚本会立即安装 fast-disk guard，这会在 ComfyUI 自身的 `main.py:262` 检查之前导入 `comfy.memory_management`（从而导入 `torch`），因此每次启动都会记录 `WARNING: Potential Error in code: Torch already imported, torch should never be imported before this point.`。现在改为在 `comfy.memory_management` 完整加载之后的第一次导入时装载 —— 即 `import comfy.utils` 内部，紧随该检查之后、且远早于 `comfy_aimdo.control.init_devices` —— 警告消失，而 guard 仍会在 aimdo 初始化之前就位。五个子补丁均报告已应用（`control`、`host_buffer`、`model_vbar`、`vram_buffer`、`mem_slice`），DiT 量化权重锁与 INT8 ControlNet 追加补丁不变，fast-disk 未被禁用也未被替换。
- 查看 [发布说明 v3.7.5](v3.7.5.md)。

## Version 3.7.4

- 修复：**HSWQ SAM3 Loader（ConvRot INT8）—— 打开保存的工作流时不再把模型标记为缺失** —— 打开保存的工作流时，前端会把恢复出来的文件名与下拉列表的选项比对，而此时选项列表仍属于恢复之前设置的文件夹，因此该节点被标记为「缺失模型」。现在下拉列表会列出工作流恢复出的文件夹，并在该列表就绪后重新执行前端的缺失模型扫描，节点不再被标记为缺失。文件下拉列表仍会跟随 `sam3_dir` 中填写的文件夹，模型仍只从该文件夹加载。
- 查看 [发布说明 v3.7.4](v3.7.4.md)。

## Version 3.7.3

- 新增：**HSWQ SAM3 Loader（ConvRot INT8）节点** -- 面向 ConvRot / TensorWise INT8 量化 SAM3（Segment Anything 3）检查点的 ComfyUI 加载节点。模型以 8 位精度（`QuantizedTensor` / `TensorWiseINT8Layout`）直接驻留 VRAM，并通过 `comfy_kitchen` 的 `int8_linear` 内核（带 `convrot` 在线激活旋转）执行；返回 SAM3 的 `model`（MODEL）以及检查点自带的文本编码器 `clip`（CLIP）。模型文件与加载来源文件夹分别选择（`sam3_name` + 必填的 `sam3_dir`）；文件下拉列表的选项会跟随 `sam3_dir` 中填写的文件夹。非 4 倍数维度的层（如 `K=2` 的 `boxRPB_embed_x`）自动回退为 float 精度计算，而所有重型 backbone 与 transformer 块仍以加速的 INT8 运行。非 INT8（FP16）SAM3 检查点正常加载（不附加 `MixedPrecisionOps`）。兼容 **HSWQ SAM3 Detect** 节点与 ComfyUI 原生 SAM3 检测 / 跟踪节点。
- 查看 [发布说明 v3.7.3](v3.7.3.md)。

## Version 3.7.2

- 新增：**HSWQ Load IPAdapter Model 节点** -- ComfyUI 加载器节点，可从任意文件夹加载 IP-Adapter 模型。可直接替代 ComfyUI IPAdapter Plus 的 `IPAdapter Model Loader`（输入 `ipadapter_file` + `ipadapter_dir`，输出 `IPADAPTER`）。无 `comfy_quant` 的 float pack 与内置节点逐字节等价（相同的 key 布局自动识别 `image_proj` / `ip_adapter`、相同的 `plusv2` / `unnorm` 文件名标志、相同的输出）。ConvRot INT8 pack 保持 INT8 代码：每个声明层被安装为 `ConvRotInt8Linear`，其 `int8_weight` 缓冲保存 INT8 代码、`weight_scale` 缓冲保存 float32 的 per-out-channel scale，forward 调用 `comfy_kitchen.int8_linear(..., convrot=True)`，因此 Hadamard 激活旋转发生在 INT8 GEMM 内部。模型只从 `ipadapter_dir` 指定的文件夹加载；留空会被拒绝，不会回退到其它文件夹。
- 查看 [发布说明 v3.7.2](v3.7.2.md)。

## Version 3.7.1

- 新增：**HSWQ Load CLIP Vision 节点** -- ComfyUI 内置 "Load CLIP Vision" 的直接替代节点（输入 `clip_name`，输出 `CLIP_VISION`）。无 `comfy_quant` 的 float pack 通过 `comfy.clip_vision.load` 逐字节等价于 stock 节点；ConvRot INT8 pack（如 `CLIP-ViT-H-14_hswq_convrot_int8.safetensors`）的声明层会被原地替换为 `mixed_precision_ops` `Linear`（`int8_tensorwise`，`convrot=True`），通过 `comfy_kitchen` 执行真正的 INT8 GEMM。验证：声明的 92 / 92 层全部 armed，INT8 与 FP16 的 image_embeds cosine 0.999988，rel_l2 0.496 %，全部 finite。仅接受所有 `comfy_quant` 层均为 `int8_tensorwise` 的 pack；其它格式会被显式 `RuntimeError` 拒绝，避免静默地把代码值当作 float 计算。
- 查看 [发布说明 v3.7.1](v3.7.1.md)

## Version 3.7.0

- 新增 / 修复：**ConvRot INT8 与 Hybrid ConvRot NVFP4 模型（Z Image 与 Krea2）全面支持 LoRA 与 LoKr（Kronecker 积）** -- 针对 ComfyUI 官方重构的 `WeightAdapterBase`（`LoRAAdapter`、`LoKrAdapter`）导致的形状不匹配（`11363x6144 and 1536x1536`）及量化重算丢失问题，全面升级了 HSWQ 低秩残差烘焙与前向计算体系：
  - **适配 ComfyUI WeightAdapter 架构变革**：彻底解决上游将 LoRA 内部管理重构为面向对象 `WeightAdapterBase` 体系后引发的不兼容。HSWQ 绕过传统「反量化 → 叠加 → 重新量化」导致的微小差值（0.1%-0.8%）被 8bit/4bit 量化精度截断抹除以及 ConvRot 阿达马旋转基底破坏的问题，保留打包量化权重并在 Forward 阶段无损叠加浮点残差。
  - **原生 LoKr（LyCORIS Kronecker 积）残差前向计算**：`_extract_lora_residual` 与 `_add_krea2_lora_residual` / `add_zi_lora_residual` 现已原生识别并提取 `LoKrAdapter` 权重（`w1`, `w2`）。针对 Krea2 等广泛使用的 LoKr 格式 LoRA（如 `realism_engine_krea2_v3.1`），前向计算通过分组张量变换（`inp.reshape(*inp.shape[:-1], q, s)`）执行高效的 Kronecker 积运算 $(W_1 \otimes W_2)x$，无需实例化庞大的稠密权重矩阵，彻底消除维度不匹配崩溃。
  - **全架构全要素通过验证**：实测确认 Z Image Hybrid NVFP4、Z Image ConvRot INT8 与 Krea2 ConvRot INT8 全格式在单卡及 DisTorch2 多卡克隆环境下，LoRA / LoKr 均完美生效并保持浮点精度与显存压缩优势。
  - **修复 UnboundLocalError**：修复了 `patches/comfy_quant_int8.py` 中函数内部同名导入遮蔽模块全局变量导致的 `UnboundLocalError: cannot access local variable 'apply_comfy_quant_int8_patches'` 加载崩溃。
- 查看 [发布说明 v3.7.0](v3.7.0.md)

## Version 3.6.9

- 新增：**ControlNet 模型的量化 Conv2d 支持** -- 此前的 ControlNet pack 将全部 Conv2d 权重保留在 FP16，压缩率因此受限：SD1.5 ControlNet 携带约 440 MB 的 3×3 conv 权重（占文件 64%），从未离开 FP16，pack 压缩率停留在约 15.9%，而 Linear 半边单独压缩了 44%。当 checkpoint 实际携带量化 Conv2d 层时，加载器现在注入 HSWQ 量化 Conv2d（沿 in_channels 旋转、per-out-channel scale `[out, 1, 1, 1]`、在线激活旋转）：
  - **检测**：`nodes/hswq_load_convrot_int8_controlnet.py` 与 `nodes/hswq_model_patch_loader.py` 中新增 `_has_int8_comfy_quant_conv2d()`，仅当某个 `int8_tensorwise` `comfy_quant` 层落在 4D 权重上时返回 True。量化层全为 Linear 的 pack 加载路径逐字节保持不变。
  - **注入**：`custom_operations` 现在在 `_int8_quant_conv_scope()` 内构建，并显式应用 `_patch_ops_decode_and_conv()` -- 没有它 ops 类上没有 Conv2d，int8 载荷会被当作 float 读取。patch 失败将抛出并中止加载，而不是静默通过。
  - **实测（SD1.5 recolor ControlNet，61 个 Conv2d 中量化 24 个 -- 其余 37 个 in_channels 不能被 group size 整除）**：pack 607,603,903 B → 411,127,471 B（**压缩率 43.1%**，−187.4 MiB）；route declared 77 / INT8 77 / not applied 0；与 source 的输出差 cosine mean 0.9996957 / min 0.9996680；256 项 gate mean 0.999861 / min 0.999834 PASS；渲染帧目视检查无伪影。仅 Linear 的 pack 实测 cosine mean 0.9997190 / min 0.9996969 -- Conv2d 一半以 2.3e-05 的 cosine 代价换来 187.4 MiB。
  - **回归**：既有仅 Linear 的 ControlNet pack 加载不变（`applies`，53/53），Qwen-Image model patch 路径加载不变（602 张量）。
- 查看 [发布说明 v3.6.9](v3.6.9.md)

## Version 3.6.8

- 修复：**SDXL ConvRot INT8 走 stock CheckpointLoaderSimple 时输出全黑图（ComfyUI v0.44 更新后）** -- ComfyUI 更新至 v0.44.0 后，通过 stock `CheckpointLoaderSimple` 节点加载 SDXL ConvRot INT8 checkpoint 会出现整图全黑（任务状态 success、latent 全为 NaN）：
  - **根因**：ComfyUI stock `MixedPrecisionOps` 只含 `Linear` / `MoEExperts` / `Embedding`，**没有 `Conv2d` 类**（至少自 v0.42.5 起如此，经 git 历史实测确认）。HSWQ 的量化 Conv2d 只在 **INT8 conv scope 打开期间**注入到该 ops 类中，而 scope 仅由 loader 专用加载路径打开 -- `comfy.sd.load_checkpoint_guess_config`（stock 节点直接调用的路径）从不打开它。于是 v0.44 下 conv 权重以 **int8 原始值直接 cast 成 fp16（`weight_scale` 未应用）**加载，每个输出通道被放大到正确的约 `1/scale_i` ~ **1300 倍**（实测：loader 侧 std 29.255 vs 正确 dequant std 0.02229）。forward 激活值溢出 fp16（实测首个 inf 出现在 `input_blocks.3.0.op`），下一层 GroupNorm 把所有元素转成 NaN，DiT 输出全 NaN -- 即全黑图。FP16 checkpoint 不受影响，因为其加载根本不走向量化路径。
  - **修复**（`patches/comfy_quant_int8.py`）：新增围绕 `comfy.sd.load_checkpoint_guess_config` 的 wrapper，**仅当 checkpoint 为 SDXL/SD1.5 系 INT8 pack**（按 block key 检测：存在 `input_blocks` / `middle_block` / `output_blocks` 且不含 DiT block key -- `checkpoint_needs_hswq_int8_conv2d`）时，在加载窗口打开 INT8 conv scope。scope 内 loader 的 `mixed_precision_ops_force_conv` 注入 HSWQ 量化 Conv2d，其 `_load_from_state_dict` 构建带 scale 与 ConvRot 元数据的真实 `QuantizedTensor`/`TensorWiseINT8Layout` 权重并在线旋转激活。该 wrapper 在 import 时安装（`_hswq_ensure_loader_scope_at_import()`），对任何 stock CheckpointLoaderSimple 加载即刻生效。**不含 SDXL/SD1.5 block key 的 checkpoint（Krea2、FLUX/DiT、MOSS）完全绕开 wrapper，不受影响。ComfyUI core 未作任何修改。**
  - **实测（对 `perfectionRealisticILXL_80_hswq_r32_1on_convrot_int8` 的单次 `apply_model` forward 探针）**：加载后 `op.weight` 为 `QuantizedTensor` / `TensorWiseINT8Layout` 且 `_hswq_convrot=True`（HSWQ Conv2d 在位，自有 `_load_from_state_dict`）。DiT forward 输出为有限值 -- **mean -0.0344 / std 0.7010 / nan 0 / inf 0** -- 对比修复前的全 NaN 输出。
  - **PromptServer AttributeError 修复**（`model_management_mgpu.py`）：ComfyUI 不再在类定义时定义 `PromptServer.instance`（由服务器在启动时创建），在脱离服务器的 offload 路径中直接读取会以 `type object 'PromptServer' has no attribute 'instance'` 崩溃。3 处直接读取全部改为 `getattr(server.PromptServer, "instance", None)` -- 恢复「未初始化时为 None」的良性行为。
- 查看 [发布说明 v3.6.8](v3.6.8.md)

## Version 3.6.7

- 添加：**HSWQ Moss-Image Prompt Enhancer**（`HSWQMossImagePromptEnhancer`）-- 专为 MOSS-Image 模型打造的提示词扩展与文本编码一体化节点，作为标准 `CLIP Text Encode (Prompt)` 节点的直接无缝替代方案：
  - **Vision-Language Model (VLM) 视觉多模态集成**：新增 `vision_llm` 下拉菜单，动态扫描并列出 `ComfyUI/models/clip` 下的大模型（如 `Qwen3_VL_4B_Thinking_abliterated_hswq_convrot_int8.safetensors`）。接入参考图像（`image`）时，由 VLM 深入解析画面视觉特征并自主撰写精细化的重构提示词，再经直连的 Qwen3.5-9B 文本编码器直接输出 MOSS-Image 所需的 `conditioning`。
  - **内嵌官方 8,398 字符提示词工程规范**：完整内置涵盖 8 大视觉维度（主体、动作、空间、场景、构图、光影、色调、原文文字严格保留）及参考图像分析规则的官方提示词工程 System Prompt。
  - **Thinking 思考模型闭合保护**：采用专用 Prompt 模板（`NO_THINK_VISION_TEMPLATE` / `NO_THINK_TEXT_TEMPLATE`），向 Assistant 注入已预闭合的空 `<think>\n\n</think>\n` 块，物理阻止思考模型（如 Qwen3-Thinking）陷入思维链循环，强制其在数秒内直接输出最终提示词。
  - **健壮容错与双路输出**：配备 `_partition_thinking` 内容兜底恢复逻辑，同时输出供采样器使用的 `conditioning` 与完整的提示词文本 `expanded_caption`（STRING），并支持前端直接展示（`OUTPUT_NODE = True`）。
- 查看 [发布说明 v3.6.7](v3.6.7.md)

## Version 3.6.6

- 添加：**CLIP 文本塔启用真正的 INT8 GEMM** -- ComfyUI 的 `int8_tensorwise` 算法声明为 `quantize_input: False`，属于 **weight-only** 格式：权重虽以 int8 留在显存，但每次矩阵乘都会先 dequant，真正的 INT8 GEMM（`comfy_kitchen` 的 `int8_linear`）根本走不到。共有两处阻塞：
  - **根因 1 - 量化矩阵乘被关闭**：`comfy/sd1_clip.py` 以 `mixed_precision_ops(quant_config, dtype, full_precision_mm=True)` 构建文本编码器，而 `full_precision_mm=True` 会使 `MixedPrecisionOps.Linear.forward` 中的 `_use_quantized` 为 false，输入同样不会被量子化。
  - **根因 2 - weight-only 分支会 dequant 权重**：即使打开量化矩阵乘，`forward_comfy_cast_weights` 的 weight-only 路径仍会在 `F.linear` 前把权重 dequant，结果依旧是用 int8 体积跑 fp16 GEMM。
  - **对策**：在 import 时安装的 runtime arm（`patches/clip_int8_gemm/arm.py`）包装 `comfy.ops.mixed_precision_ops`，使量子化调用方拿到 `full_precision_mm=False`；同时包装 `MixedPrecisionOps.Linear.forward_comfy_cast_weights`，让 `TensorWiseINT8Layout` 权重不再被 dequant，而是连同在线 ConvRot 激活旋转一起交给 `int8_linear`。**ComfyUI core 未作任何修改**；仅 `TensorWiseINT8Layout` 层走新路径，其他 layout 全部保持 stock 行为。
  - **补全缺失的 `text_projection`**：CLIP-L checkpoint 可能不带 `text_projection`，在 stock 路径下无害，但 INT8 GEMM 会带着 `None` 权重走到该投影并以 `'NoneType' object has no attribute 'device'` 崩溃。arm 在加载时以 fp16 零矩阵补全。
  - **实测（CLIP ViT-L/14，RTX 5060 Ti，batch 1，11 轮 CUDA event 计时取中位数，两次独立运行复现）**：FP16 参照 14.05 / 14.56 ms；INT8 pack 走 stock 路径 27.77 / 26.37 ms 且 **`int8_linear` 调用 0 次**；INT8 pack 启用 arm 后 19.53 / 19.74 ms 且 **`int8_linear` 调用 73 次** —— 相对 stock 路径 **-29.7 %**，而 stock 路径原本比 FP16 **慢 1.9 倍**。全部已发布 CLIP pack 均确认走 INT8 GEMM：`clip_l` 70 次、`ViT-L-14-BEST-smooth-GmP` 64 次、`Long-ViT-L-14` 73 次。
  - **保真度（256 条固定种子 42 验收集合，对比 FP16 基线）**：stock 路径 mean 0.999792 / min 0.999641 / p5 0.999711；启用 arm 后 mean 0.999712 / min 0.999548 / p5 0.999616 —— 该微小变化是动态激活量化的预期代价，两者都远高于验收阈值。
  - **体积不变**：pack 仍保持 ConvRot INT8 权重布局（文件 1631.80 MB -> 413.20 MB，常驻权重 235.90 MB -> 118.48 MB）。
- 查看 [发布说明 v3.6.6](v3.6.6.md)

## Version 3.6.5

- 添加：**SD1.5 ConvRot INT8 支持** -- SD1.5 ConvRot INT8 技术栈登陆加载器：专用内置模块 `nodes/sd1.5 int8/` 把在 HSWQ 仓库基准栈中开发、生产实测验证过的 SD1.5 技术栈移植进加载器，并为 **HSWQ Checkpoint Loader** 节点新增 **`SD1.5 ConvRot INT8`** `weight_dtype` 选项：
  - **全技术栈移植**：Triton 融合 ConvRot W8A8 IMMA Conv2d（`_int8_conv_rot_imma`，quant/dequant 核 + Hadamard 激活旋转）、INT8 linear（cuda/triton/eager 阶梯，经 `comfy_kitchen`）、Conv2d/LoRA/ControlLora/handoff 加载补丁、INT8 探测（`checkpoint_looks_like_comfy_quant_int8`）与 SD1.5 graph-arm_disabled 基准开关 -- 合并时与基准主干 byte 完全一致（4 副本 SHA256 校验，unique=1）。
  - **CUDA graph replay 执行器**：全 denoiser `_Sd15CudaGraphExecutor` 由 SD1.5 加载路径激活（含 staticize-for-capture、fail-fast arm、per-capture triton fallback）。在默认 caching allocator 下在捕获图内重放融合 triton ConvRot 核；子进程带上剥除 `backend:cudaMallocAsync` 的环境启动（async pool 拒绝 capture 内的 triton 启动 -- 实测）。
  - **Double-arm 防护**：SD1.5 技术栈可能在不同模块名下被导入（loader + hook 副本），base 对象标志 `_hswq_sd15_graph_armed` 保证每个模型无论 import 别名都只激活一次 -- 缺少防护时，实测双重包裹使 capture 失效（cudaErrorStreamCaptureUnsupported 900 -> 100% NaN 采样）。
  - **SD1.5 的 CLIP 保持 FP16**：SD1.5 pack 内置的 CLIP 以 FP16 保存（SD1.5 的 ConvRot INT8 CLIP 阶段在生产调试后放弃；与 FP16 基线的 conditioning 对比实测 cos 0.99987）。SDXL 的 CLIP INT8 完全未动。
  - **实测（production，512x512，RTX 5060 Ti）**：INT8 稳态 17.18-17.34 it/s vs FP16 15.03-15.22 it/s（**定常 +14.5%**），seed 均值 wall-clock FP16 1.72s vs INT8 1.50s（**+12.8%**），triton 失败 0，capture-fallback 0。
- 查看 [发布说明 v3.6.5](v3.6.5.md)

## Version 3.6.4

- **新增**：**SDXL ConvRot INT8 CUDA Graph 重放（CUDA-Graph Replay）集成** —— 将来自 SD1.5 INT8 技术栈的去噪器级 CUDA Graph 重放基础设施（`_Sd15CudaGraphExecutor`）正式移植集成至 SDXL ConvRot INT8 运行时，彻底消除了 Pooled 激活旋转优化后残留的逐算子 CPU 发射（launch-bound）开销：
  - **执行器与架构隔离**：集成于独立的 SDXL 专用模块 `nodes/sdxl_convrot_int8/sdxl_convrot_fast.py`（359-500 行），并通过非 `sys.modules` 的私有加载器按需加载，绝不污染或影响其他模型系列（Z Image / Krea2 / FLUX / SAM3 / SD1.5）。基于完整输入签名（排序的张量键集合）管理逐 `(x, t, context)` CUDA Graph，每次重放前严格拷贝输入缓冲区并克隆独立输出。覆盖最大潜空间边长 `_MAX_CAPTURE_LATENT_SIDE = 128`（1024x1024）；超大尺寸自动走 eager 执行。
  - **Graph-First 加载阶梯**：`patches/comfy_quant_int8.py` 中的 Checkpoint Loader（`load_checkpoint_sdxl_hswq_weight_dtype`）与 UNet Loader（`load_diffusion_model`）分支均优先尝试启用图重放（`_arm_sdxl_cudagraph`），并在图装载失败或异常时自动无缝降级至 Eager Pooled 旋转路径。架构判定适配 v2.14-comfy，同时兼容 `dm.adm_in_channels` 与 `inner.adm_channels`（SDXL=2816）。
  - **捕获期 Pooled 缓冲区防污染守卫**：彻底解决共享缓冲区在图重放时的严重数值污染问题（实测 maxdiff 2.3-4.0）。通过 `_STATE["in_graph_capture"]` / `_capture_active()` 状态标志，在预热、捕获及重放数据拷入期间强制回退至纯净（非 pooled）的标准旋转，确保录制的 CUDA Graph 保持标准算子内核与 bit-equal 完全一致，而在图不可捕获的 eager 步中仍保留 pooled 缓冲区的加速收益。
  - **AST 审计更新**：针对 v2.14-comfy 中新增的 `backends/ascend/__init__.py` 旋转调用点补充了 AST 闭环审计规则，确保各后端调用点均通过严格的安全消费契约校验。
  - **实测表现**：在 1024x1024 反向混合量化参考包的 25-seed 潜空间轨迹对比中：定常速度由 2.60-2.76 it/s（FP16 eager）提升至 **3.35-3.36 it/s（INT8 graph replay，提升 +22.1%）**，平均单图耗时由 9.23s 缩短至 **7.62s/seed（提升 +17.5%）**，且输出**完全 Bit-identical（final cosine mean 0.96223，0/25 分叉）**。
- 详见 [发布说明 v3.6.4](v3.6.4.md)

## Version 3.6.3

- **新增**：**SDXL ConvRot INT8 CLIP 支持** —— 现在可将检查点内嵌的 SDXL 文本编码器（CLIP-L `conditioner.embedders.0` 与 CLIP-G `conditioner.embedders.1`）量化为 **ConvRot INT8** 并在 ComfyUI 中正确加载：
  - **加载器**：`nodes/sdxl_convrot_int8/sdxl_clip_quant.py`（SDXL 专用）使文本编码器加载路径消费 CLIP 量化元数据（`te_model_options["quantization_metadata"]`），将 CLIP-G 的伴随键（`.comfy_quant` / `.weight_scale`）重映射为 `transformers_convert` 赋予权重的 HuggingFace 布局，并按 FP16 路径补全检查点中缺失的 `clip_l.text_projection`（全零）。仅由 `SDXL ConvRot INT8` 加载分支启用；按路径加载，绝不被其他系列 import。
  - **转换脚本**：`hswq/sdxl/quantize_sdxl_clip_int8.py` —— 基于规则的 **FP16 保护**集（保持 FP16），其余为完整 ConvRot INT8。保护集与模型无关，经四个 SDXL 检查点实测一致：CLIP-L `embeddings.token_embedding` / `embeddings.position_embedding` / `encoder.layers.0.mlp.fc1` / `encoder.layers.0.mlp.fc2`；CLIP-G `token_embedding` / `transformer.resblocks.*.mlp.c_proj`（全部）/ `transformer.resblocks.{2,29}.attn.out_proj`。
  - **实测**：在保护集下，SDXL CLIP INT8 与 FP16 CLIP 在统计上不可区分 —— 25 seed 潜空间轨迹对比 FP16 基线：**mean final-cos 0.96223（CLIP INT8）vs 0.96230（CLIP FP16），0/25 分叉**，INT8 快 +17.2%（9.37s -> 7.75s/seed，1024x1024）。
  - **为何 SDXL（与 SD1.5）需要此支持而 Krea2 / Z Image 不需要**：Krea2 / Z Image 使用的 Llama 系文本编码器在 `llama_detect` 内部检测量化；而 SDXL / SD1.5 的 CLIP 类没有自检测，必须在加载器侧注入元数据。
- 详见 [发布说明 v3.6.3](v3.6.3.md)

## Version 3.6.2

- **移除**：**彻底移除 Tensor Boost（Blackwell CUDA Graph）功能与运行时代码** —— 继 v3.6.1 终止 SDXL NVFP4 开发后，此前专为 SDXL NVFP4 设计的 CUDA Graph 加速机制 Tensor Boost 已无存在必要，本次更新进行了全方位的彻底清理：
  - **节点 UI**：从 `HSWQ Sampler`（`HSWQSampler`）与 `HSWQ Ultimate SD Upscale`（`HSWQUltimateSDUpscale`）节点中彻底移除了 `tensor_boost` 开关部件。
  - **文档说明**：从 `README.md` 与 `zhmd/README.md` 中全面清理了所有关于 Tensor Boost 的说明段落、性能表格及 RTX 5090 开启建议。
  - **运行时与底层代码**：彻底删除了 `nodes/sdxl_convrot_nvfp4/` 下的 CUDA Graph 捕获与重放基础设施（共删除 523 行代码，涉及 `nvfp4_runtime.py`、`nvfp4_forward.py`、`nvfp4_conf.py`、`comfy_quant_nvfp4.py`），包括形状共享图缓存、逐权重图缓存、静态缓冲区拷贝逻辑以及 `is_nvfp4_cudagraph_enabled()`。历史 SDXL NVFP4 模型的推理执行直接运行在稳定轻量的 Eager Pooled GEMM 路径上，彻底消除了显存图静态膨胀与 CUDA 图异常风险。
- 详见 [发布说明 v3.6.2](v3.6.2.md)

## Version 3.6.1

- **移除**：**SDXL ConvRot NVFP4 开发终止 / 移除 UI 选项与评测脚本** —— 从 `HSWQ Checkpoint Loader (SDXL)`（`HSWQCheckpointLoaderSDXL`）节点的 `weight_dtype` 下拉菜单中移除了 `ConvRot NVFP4` 选项，并删除了 SDXL NVFP4 专用评测脚本 `nodes/nvfp4bench_sdxl.py`（594 行）。上游确定性潜空间轨迹测试表明，4-bit 精度（NVFP4）在 SDXL 上无法保证潜空间轨迹一致性（最终轨迹余弦均值未达 0.90，旧版 SSIM ~0.95 实受 VAE 解码掩盖）；SDXL 正式转为全面专注于 **ConvRot INT8（reverse hybrid）**。为保持对已发布历史模型的向后兼容性，`weight_dtype="default"` 时的 `checkpoint_looks_like_comfy_quant_nvfp4` 自动检测机制依然保留。同时，原共享包 `nodes/nvfp4/` 重命名为 SDXL 专用包 `nodes/sdxl_convrot_nvfp4/`，Z Image NVFP4 相关代码亦统一归拢至自闭环包 `nodes/zimage_convrot_nvfp4/`。
- 详见 [发布说明 v3.6.1](v3.6.1.md)

## Version 3.6.0

- **移除**：**Krea2 ConvRot NVFP4 支持终止 / 代码删除** -- 从 UNet 加载器（普通版 + DisTorch2 版共用选项表）移除 `Krea2 ConvRot NVFP4` `weight_dtype` 选项；删除 `nodes/krea2_convrot_nvfp4/load_unet.py`（182 行）与 `nodes/krea2_convrot_nvfp4/nvfp4_comfy_parity.py`（178 行）；包重命名 `nodes/krea2_convrot_nvfp4/` -> `nodes/krea2_convrot_int8/`；删除该包中 8 个 NVFP4 专用模块（`int8_load` 236 / `int8_conf` 264 / `int8_gemm` 316 / `int8_runtime` 616 / `int8_tc_gate` 129 / `int8_addmm_patch` 111 / `int8_hadamard` 194 / `kitchen_quant_ops_repair` 435 行）；并从保留的 3 个模块（`comfy_quant_int8_krea2.py`、`int8_forward.py`、`int8_lora_bake.py`）中剥离 NVFP4 专用代码路径（`apply_comfy_quant_nvfp4_patches` 更名 `apply_comfy_quant_int8_patches`）—— 两次删除提交合计删除 3,896 行。保留模块现仅服务 **Krea2 ConvRot INT8**（stock INT8 forward + 低秩 LoRA 残差；共享 peel 标记 `_hswq_nvfp4_stack_ver=2` / `_hswq_nvfp4_orig_mp` / `_hswq_nvfp4_full_forward` 为 SDXL / Z Image peel walker 保留）。SDXL ConvRot INT8、SDXL ConvRot NVFP4、Z Image INT8、Z Image ConvRot NVFP4：**0 字节变更**（以 git blob 哈希对比 v3.5.9 与 HEAD 实测，`nodes/nvfp4/`、`nodes/zimage_nvfp4/`、`nodes/sdxl_int8/` + INT8 loader 节点共 27 个文件）。
- 详见 [发布说明 v3.6.0](v3.6.0.md)

## Version 3.5.9

- **恢复**:**恢复 v3.4.8 中删除的 SAM3 节点** -- 从 v3.4.7 的 git 历史忠实复现:`HSWQ SAM3 Loader (ConvRot INT8)`(`HSWQSAM3Loader` / `HSWQLoadConvRotINT8SAM3`)与 `HSWQ SAM3 Detect`(`HSWQSAM3Detect`,输出 `masks` / `bboxes` / `image`),并包含 `png/sam3.png` 与 `__init__.py` 节点注册。`patches/comfy_quant_int8.py` 中的 SAM3 INT8 加载补丁此前一直保持生效,因此本次仅恢复了节点文件与注册。
- 详见 [发布说明 v3.5.9](v3.5.9.md)


- **移除**：**从 UNet Loader 中移除 `attention_accel` 选项** —— 从 `HSWQ ConvRot INT8/ConvRot NVFP4 UNet Loader`（`HSWQFP8E4M3UNetLoader`）节点中移除了 `attention_accel` 下拉菜单部件（`default` / `sa2`）及内置的 SageAttention2 注入逻辑。注意力加速逻辑解耦后更适合通过专用的外部补丁节点（例如 `Patch Sage Attention`）灵活处理。同时完全保留向后兼容性：包含旧版 `attention_accel` 参数的已保存工作流通过关键字参数（`**kwargs`）自动吸收，仍可无缝直接运行。
- 详情见 [发布说明 v3.5.8](v3.5.8.md)。

## Version 3.5.7

- **修复**：**ComfyUI v0.38 fast-disk 原生读取崩溃/失效** -- v0.38 将 comfy-aimdo 存储读取迁移到 fast-disk 专用路径，跨线程调用原生读取会崩溃或静默失败。新增 prestartup 守卫（patches/comfy_aimdo_fastdisk_guard.py）：把全部原生 aimdo 读写绑定到单一 owner 线程、原生调用在调用线程上直跑（不经队列跳转）、图捕获读取保持 inline、卡死的读取槽自动复位、原生路径失败回退 mmap -- 恢复 v0.36 级稳定性，fast-disk 保持启用。
- **新增**：**Distorch HSWQ purge 的清除闸门复位 API** -- patches/hswq_purge_rearm.py 新增 hswq_purge_rearm_state()；DisTorch purge（DisTorchPurgeVRAMV2 Method 2d）为模型交接剥离 HSWQ 叠层后，各家族残留的模块级 apply 闸门被复位，下一个 prompt（Z Image ConvRot NVFP4 / Qwen + ControlNet ConvRot INT8 / Krea2 / SDXL）在同一进程内干净重载，不再继承被剥离的状态。消除连续 prompt 交替出坏图的竞态。
- **新增**：**DiT 量化权重锁改为节点补丁** -- DiT quant-lock 守卫从 comfy/ops.py 核心改动（每次 ComfyUI 更新都会丢失）迁移到 patches/comfy_dit_quant_lock.py，经 prestartup 钩子在导入时安装并做锚点校验。ComfyUI 更新后无需再改核心文件。
- **修复**：**Lumina2 在 Blackwell（sm_120）上崩溃** -- comfy_kitchen 的 rms_rope 无 sm_120 内核；patches/comfy_quant_int8.py 改为安装安全 fallback，不再让 C++ 后端直接 abort 进程。
- 详细见 [发行说明 v3.5.7](v3.5.7.md)。## Version 3.5.6

- **修复**：**CPU 文本编码器路径上的 INT8 Linear dtype 不一致** —— 使用 `comfy_kitchen` **0.2.36**（ComfyUI 2026-09-30）时，`TensorWiseINT8Layout.dequantize()` 现在会把反量化后的张量恢复为 **`params.orig_dtype`**（bfloat16）。而 `patches/comfy_quant_int8.py` 中 HSWQ 的 INT8 **非对齐 GEMM 回退**会把 **bfloat16 权重** 连同 **float32 激活** 传给 `torch.nn.functional.linear()`，抛出 `self and mat2 must have the same dtype, but got Float and BFloat16`。当 CLIP/文本编码器运行在 **CPU** 时触发（例如 `CLIPLoaderMultiGPU` 设 `device=cpu` —— 已在 Qwen-Image ConvRot INT8 文本编码器上复现）。现在回退在调用 `F.linear` 之前会把 weight/bias 转换为解析出的 `out_dtype`（激活 dtype）。**仅 CPU 回归**：CUDA 对齐路径走真正的 `int8_linear` 内核，从不受影响；INT8 权重仍以 INT8 常驻 VRAM，只有回退路径会反量化。
- 详情见 [发布说明 v3.5.6](v3.5.6.md)。

## Version 3.5.5

- **修复**：**comfy_kitchen 0.2.36 下 INT8 Linear 崩溃** —— `comfy_kitchen` 0.2.36（2026-09-30）为 `backends.cuda.int8_linear` 新增了 `input_act_weight` / `input_act_eps` / `residual` / `residual_scale` 四个参数，ComfyUI 本体 `comfy/ops.py`（`linear_input_act`）已改为传入它们。而 HSWQ 的未对齐 GEMM 回退包装器仍保留旧的 8 参数签名，导致每次 INT8 Linear 调用都抛出 `TypeError: _safe_cuda_int8_linear() got an unexpected keyword argument 'input_act_weight'`（已在 Z Image / Lumina2 ConvRot NVFP4 LoRA + USDU 路径复现）。`patches/comfy_quant_int8.py` 中的包装器现可接收这四个新参数以及 `**extra_kwargs`，并仅转发已安装 `int8_linear` 实际声明的参数（通过 `inspect.signature` 探测），因此新旧 `comfy_kitchen` 均可正常工作。反量化回退路径现也像原生算子一样应用 `input_act` 与 `residual`。INT8 权重仍以 INT8 常驻 VRAM，仅未对齐路径会反量化，行为与以往一致。
- 详情见 [发布说明 v3.5.5](v3.5.5.md)。

## Version 3.5.4

- **新增**：**HSWQ ConvRot INT8/ConvRot NVFP4 UNet Loader (DisTorch2)** —— UNet 加载器的 DisTorch2 版本（后端移植自 [ComfyUI-MultiGPU](https://github.com/pollockjj/ComfyUI-MultiGPU)，GPL-3.0），可将**整个 UNet** 放到显存之外（virtual VRAM + donor device，例如 `cpu`）。当前仅验证 **Krea2 ConvRot INT8**；面向**将来开发的大尺寸 HSWQ ConvRot NVFP4**。
- 详情见 [发布说明 v3.5.4](v3.5.4.md)。

## Version 3.5.3

- **修复**：**Krea2 文本编码器（Qwen3-VL-4B）ConvRot INT8 在图像条件编码时崩溃** —— `NoCapableBackendError: No backend can handle 'dequantize_int8_embedding': eager: q: dtype torch.float16 not in {torch.int8}`。ComfyUI 的 `cast_bias_weight()` CPU 分支（动态 VRAM 加载下生效：模块带有 `_v` 且目标设备为 CPU）会把**已经反量化后的 fp16 表**交给量化 `Embedding` 的 forward，而 `int8_tensorwise` 分支仍将其送入 INT8 的 `TensorWiseINT8Layout.dequantize_embedding` gather，其 `comfy_kitchen` 后端要求 `q` 为 int8。现在 `patches/comfy_quant_int8.py` 会在 `_patch_comfy_kitchen_int8_gemm_fallback()` 内安装安全的 `dequantize_embedding` 替换：真正的 int8/uint8 存储仍委派给原生 kitchen 算子（正常路径与性能完全不变），非 int8（已反量化）表则直接按行 gather，不再重复应用 scale/ConvRot。该修复是通用健壮性回退而非特定模型专属：覆盖任何经由该 CPU 分支到达的 `int8_tensorwise` 嵌入（Krea2/Qwen3-VL 的 `visual.pos_embed`、语言模型的 `embed_tokens` 等），不含 INT8 嵌入的模型不受影响。
- 详情见 [发布说明 v3.5.3](v3.5.3.md)。

## Version 3.5.2

- **新增**：**SDXL ConvRot INT8 内核快速路径** —— SDXL ConvRot INT8 的 Linear/Conv2d 路径改为使用**池化输出缓冲区**旋转激活（`torch.matmul(..., out=)`，使用激活自身的 dtype，不再提升到 fp32），并关闭 **CUDA fused ConvRot 内核**。该快速路径**仅限 SDXL 且完全分离**：实现位于专用模块 `nodes/sdxl_int8/sdxl_convrot_fast.py`；`patches/comfy_quant_int8.py` 仅新增一个 SDXL 判定函数、一个私有（不注册到 `sys.modules`）加载器与两处 SDXL 门控调用；`nodes/native_convert_int8.py` 无任何改动。内核仅在被 arm 的 SDXL forward 期间替换，并在 `finally` 中恢复为完全相同的对象；若已安装的 `comfy_kitchen` 调用点与审计模式不符，fail-closed 调用点审计将**拒绝对该模型 arm**。Z Image / Krea2 / FLUX / SD1.5 / SAM3 / ControlNet / Qwen 以及所有 NVFP4 路径均不受影响（对它们而言该模块从不被 import 或加载）。
- 详情见 [发布说明 v3.5.2](v3.5.2.md)。

## Version 3.5.1

- **新增**：**UNet Loader 的 SageAttention2（SA2）加速** —— **HSWQ ConvRot INT8/ConvRot NVFP4 UNet Loader** 新增 **`attention_accel`** 选项（`default` / `sa2`）。
  - **`default`**：ComfyUI 原生 attention，不安装任何补丁 —— 与既往版本完全一致。
  - **`sa2`**：将已加载模型的 attention 替换为 **SageAttention2**（`sageattn`，INT8 QK `per_warp` + FP8 PV，sm120 自动路径）。mask 与 `head_dim > 256` 自动回退到 SDPA；内核失败按每次调用回退，覆盖率以 `[HSWQ SA2] attention calls: total=... sa2=... errors=...` 输出。
- **支持模型（4 种模式，分别独立分发）**：**Z Image ConvRot INT8**、**Z Image ConvRot NVFP4**、**Krea2 ConvRot INT8**、**Krea2 ConvRot NVFP4**。模式由检查点本身判定（comfy_quant `int8_tensorwise` / `nvfp4` 扫描 + Krea2 `txtfusion.projector` 标记），再与所选的 `weight_dtype` 交叉校验，并在安装前再次校验已加载模型的类。不一致时**拒绝安装 SA2** 并记录警告，绝不混用模式。
  - **按模型启用**：SA2 仅在该 MODEL 的 forward 执行期间生效；同一图中的其他模型保持原生 attention。
  - **实测**：attention 内核约快 **2.3x**；端到端 **-11.4%**（Z Image ConvRot INT8）与 **-15.4%**（Z Image ConvRot NVFP4）（RTX 5060 Ti），bifurcated `0/20`。
- **不支持**：**SDXL**（`HSWQ Checkpoint Loader (SDXL)`）没有 `attention_accel` 选项，也没有 SA2 代码路径 —— 仅限 Z Image / Krea2。
- **注意**：**不要**与 `Patch Sage Attention DM`（ComfyUI-DistorchMemoryManager）叠加 —— 两者都会补丁 attention。使用 `attention_accel=sa2` 时请旁路该节点。需要 `sageattention` 包（仅在选择 `sa2` 时导入）。
- 详情见 [发布说明 v3.5.1](v3.5.1.md)。

## Version 3.5.0

- **新增**：**HSWQ Model Patch Loader（`HSWQModelPatchLoaderCustom`）** - 加载模型补丁（ControlNet、feature projector 等），支持 **CPU offload** 与 **ConvRot INT8**。权重在 VRAM 中保持 INT8（`QuantizedTensor` / `TensorWiseINT8Layout`，comfy-kitchen `int8_linear` 在线 ConvRot 旋转）；`cpu_offload` 可在 CPU 内存中构建补丁；计算 dtype 自动选择 BF16（Ampere+）/ FP16（Turing）。移植自 ComfyUI-NunchakuFluxLoraStacker 的 `ModelPatchLoaderCustom`；可与标准 apply 节点（`QwenImageDiffsynthControlnet` / `ZImageFunControlnet` / `USOStyleReference`）配合使用。
- **修复**：**SAM3 / SAM3.1 ConvRot INT8 支持恢复** - 恢复 comfy_kitchen INT8 非对齐 GEMM 回退（K/N 非 4 的倍数维度的层（如 SAM3 `boxRPB_embed_x` K=2）自动反量化回退到 float，不再导致 `cublas_gemm_int8` 崩溃；权重仍以 INT8 保存在 VRAM），以及 SAM3 加载补丁：`process_clip_state_dict` 对预分割 `language_backbone` 键的重映射（修复 "clip missing" -> 文本嵌入损坏 -> 空/黑掩膜）与 SAM3 门控的 `load_state_dict_guess_config` 处理（CLIP/Conv2d 键反量化，所有 Linear 层保持真 INT8）。标准 Comfy SAM3/SAM3.1 节点现在可以正确加载 ConvRot INT8 检查点（已在 SAM3 与 SAM3.1 上验证）。
- 详情见 [发布说明 v3.5.0](v3.5.0.md)。

## Version 3.4.9

- **改进**：**HSWQ ControlNet Loader (`HSWQControlNetLoader`) 动态计算 Dtype 适配，全面兼容 Turing (sm_75) 及旧代 GPU** —— 解决了在缺乏原生 BF16 硬件 Tensor Core 的 NVIDIA Turing（RTX 2000 / GTX 1600 系列）及更早架构上可能发生的 BF16 运行时错误与隐式 FP32 升精度开销。
  - **动态架构检测**：利用 `comfy.model_management.should_use_bf16()`，在现代 GPU（Ampere / Ada / Blackwell）上自动采用 `torch.bfloat16`，在 Turing / Pascal 架构上安全采用 `torch.float16`。
  - **无损 INT8 显存节省**：量化权重在显存中严格保持 8-bit（`TensorWiseINT8Layout`），避免无谓的 FP32 显存膨胀，并在所有 GPU 世代上均能实现最大化的显存缩减效果。
  - **完全向后兼容**：节点输入输出接口与现有工作流完全保持不变；非量化及 FP8 回退路径完全透明。
- 详情见 [发布说明 v3.4.9](v3.4.9.md)。

## Version 3.4.8

- **移除**：**HSWQ SAM3 Loader（ConvRot INT8）与 HSWQ SAM3 Detect 节点** - SAM3 节点相关代码（加载器、检测节点、补丁、指南）已从树中移除。经测试（及 r/StableDiffusion 社区确认）证明**专用加载器并非必需**：启动时补丁（`_patch_load_state_dict_guess_config_int8` 的 `is_sam3` 门控）已能让标准加载器（`CheckpointLoaderSimple` / 默认 Comfy SAM3.1 节点）自动处理 ConvRot INT8 SAM3 检查点，包括 MixedPrecisionOps 附加与 CLIP 键重映射。树已恢复到基线 `d33862a`（`191ddbc`）；全部技术工作（补丁、节点、技术指南）仍保留在 git 历史中供参考。
- 详情见 [发布说明 v3.4.8](v3.4.8.md)。

## Version 3.4.6

- **修复**：**SDXL anytest LoRA 型 ControlNet（ControlLora）在 ConvRot INT8 / Hybrid ConvRot NVFP4 基座上的失效与不染色问题** —— 两阶段根治（症状：先是控制完全无效，之后输出被锁定为线稿 —— 黑白、不染色、强度滑块失效）：
  - **ControlLora 借用权重反量化 v3**（`c60bb0b`，`patches/comfy_quant_int8.py` + `__init__.py`）：`ControlLora.pre_run` 会将基座 UNet 的 state_dict 借入浮点 control model；量化基座下这些权重是坏的 —— comfy-kitchen 的 ConvRot 反量化仅支持 2D（4D Conv2d 抛 `NoCapableBackendError` → 回退为原始 ±127 qdata），且 HSWQ 武装的 Conv2d 权重处于旋转基（`qt.dequantize()` 成功但得到 W_rot）。v3 wrapper 现在按模块反量化（qdata × scale）并对 4D Conv2d 做逆旋转，并在启动时无条件安装。
  - **`HSWQCheckpointLoaderSDXL` INT8 路由**（`152c1dc`，`__init__.py`）：节点此前直接调用 `load_checkpoint_guess_config` 并忽略 `weight_dtype="int8_tensorwise"`。ConvRot INT8 checkpoint 的 Conv2d 量化层以原始 int8 qdata + `weight_scale` + `comfy_quant` sidecar（groupsize 64）存储；未走 INT8 Conv2d 加载作用域时保持为原始 ±127 —— 基座 UNet 前向崩溃（NaN），ControlLora 控制输出爆炸 `[731, 123352, 183752, NaN]` → 输出被锁定为线稿。节点现在将 int8_tensorwise（或自动检测的 comfy_quant INT8）委托给 INT8 感知的 `load_checkpoint_sdxl_hswq_weight_dtype`；同时修复 `_unrotate_conv2d` 中 Hadamard 矩阵的设备不匹配（采样时 `ControlLora.pre_run` 内的 CPU/CUDA 崩溃）。
  - **文档**：`md/HSWQ_SDXL_ANYTEST_CONTROLLORA_CONVROT_INT8_NVFP4_FIX_GUIDE.md` 重写为 v2（根本原因、代码、验证：控制范数正常 `[720, 1229, 1415, 1553]`、端到端彩色生成 sat 73.5、结构 L1 0.299）。
- **变更**：HSWQ ControlNet Loader 更名为 `HSWQControlNetLoader`，带别名（`HSWQLoadConvRotINT8ControlNet`）并归入 `loaders` 分类（`d208c58`）。
- 详情见 [发布说明 v3.4.6](v3.4.6.md)。

## Version 3.4.5

- **修复**：**Z Image tcon（TC/W4A4）NVFP4 在 DisTorch HSWQ 完整 purge 后的第 2 次生成噪声** —— purge 后第 2 次生成时 bake 结果为 `nvfp4_baked=0 other_qt_baked=83`（NVFP4 层被误判为 `other_qt`，跳过 ConvRot 逆旋转/再旋转），产生噪声。两部分根治：
  - **`_load_wrap_ok` 门控**（`nodes/zimage_nvfp4/zi_comfy_quant_nvfp4.py` 的 `apply_comfy_quant_nvfp4_patches()`）：early-return 现在还会校验可被 purge 剥离的 `ops._load_quantized_module` 包装是否仍处于武装状态（`_hswq_nvfp4_full_load` 标记）。若 purge 已剥离包装，则不再信任过期的 `_PATCHES_APPLIED` 标记，而是落入完整重新应用路径（重新包装 + `arm_nvfp4_module`），使重载时 `_hswq_nvfp4_convrot` 重新武装，NVFP4 层恢复正确 bake。
  - **`_install_permanent_dynamic_load_guard()`**（`nodes/zimage_nvfp4/load_unet.py`）：一个永久的 `ModelPatcherDynamic.load` 外层守卫，**不带** `_hswq_zi_nvfp4_lora_bake` 标记，因此 purge 深度清理会绕过它；每次 `Dynamic.load` 都会通过 `_ensure_dynamic_load_bake_wrap()` 重新武装 ConvRot NVFP4 LoRA bake 钩子（已武装时为 no-op）。
  - **文档**：`md/HSWQ_TCON_NVFP4_SECOND_GEN_NOISE_FIX.md` —— 以 `1156f00` 为基线的完整指南（问题、根本原因、文件、完整代码、代码含义）。
- 详情见 [发布说明 v3.4.5](v3.4.5.md)。
## Version 3.4.4

- **新增**：**HSWQ ControlNet Loader (ConvRot INT8)**（`HSWQControlNetLoader` / `HSWQLoadConvRotINT8ControlNet`）节点 —— 支持在 ComfyUI 中直接加载 ConvRot / TensorWise INT8 量化 ControlNet（如 Qwen Image Fun ControlNet 等），权重在显存中保持 INT8 并走 `comfy_kitchen` 的 `int8_linear` 执行；通过强制 BF16 模块图构建与显式注入 `int8_tensorwise` MixedPrecisionOps，解决 ComfyUI 原生 `controlnet_load_state_dict` 的 INT8 梯度初始化崩溃问题。
- 详情见 [发布说明 v3.4.4](v3.4.4.md)。

## Version 3.4.3

- **新增**：**Z Image Hybrid ConvRot NVFP4 — Tensor Core（TC / W4A4）opt-in 路径**。Z Image 的 Linear 热路径现在可以以 **W4A4 TC**（NVFP4 权重 × 4-bit 旋转激活，走原始 `cublas_gemm_blockwise_fp4` GEMM）运行，取代之前的 **Comfy parity W4A16**（NVFP4 权重 × fp16 激活）。由 **轨迹保真度验证** 把关 — 最终 cos ≈ parity（0.951 vs 0.952，0 分叉）— 因此 TC 不会带来系统性质量损失，同时解锁 Tensor Core 加速。
  - **`input_scale` 校准**：TC 需要每层校准过的 `input_scale`（在旋转域中测得 `amax / 2688`，独立的 `calib_input_scale_nvfp4.py` 步骤 — 非直方图搜索）。把未校准的 checkpoint 强制走 TC 会导致质量崩溃。
  - **Loader opt-in 优先级**：`HSWQ_ZI_FORCE_PARITY=1` > `HSWQ_ZI_FORCE_TC=1` > 自动检测 `*.input_scale`；`checkpoint_has_input_scale()` / `zi_use_tensorcore()` 控制该路径。
  - **GEMM 模式明确化**：addmm（`scaled_mm` 命中 vs 反量化回退）与 parity/TC 前向计数器使日志中的激活模式一目了然。
- 详情见 [发布说明 v3.4.3](v3.4.3.md)。

## Version 3.4.2

- **修复**：**HSWQ Torch Compile** 在日语 Windows 上的崩溃 — `BackendCompilerFailed`（`AssertionError: Mixing fake modes NYI`，backend=`inductor`），发生于 USDU + Lumina2 NVFP4 + HSWQ Torch Compile，修复了两个根本原因：
  - **`Mixing fake modes NYI`**：NVFP4 FP4 反量化 LUT（`F.embedding`）在 inductor AOT fake tracing 下重新进入分派。`hswq::dequantize_nvfp4` 现在是带有 `register_fake` 元内核的 `torch.library.custom_op`（数值一致）。
  - **cp932 `UnicodeDecodeError`**：torch inductor 的 `load_template` 通过裸 `open()` 在 Windows ANSI 代码页上读取 `*.py.jinja`。新增幂等的 `win_utf8_patch.py`（从 `prestartup_script.py` 和 `__init__.py` 加载）强制 UTF-8，使 `torch.compile(backend="inductor")` 现在无需 `PYTHONUTF8=1` / `PYTHONIOENCODING=utf-8` 即可运行。
- 详情见 [发布说明 v3.4.2](v3.4.2.md)。

## Version 3.4.1

- **新增 / 发布**：**Z Image / ZIT Hybrid ConvRot NVFP4** 量化方法与已发布模型。混合包将 **Linear NVFP4（Tensor Core `scaled_mm_nvfp4`）** 与 **INT8 protect（Conv2d / 敏感度选择）层** 结合，通过 **HSWQ ConvRot INT8/ConvRot NVFP4 UNet Loader**（`weight_dtype`：`ConvRot NVFP4`）走与 `hswq/benchmark` 一致的 **Comfy parity** 路径（stock GEMM + online act rotate），与 SDXL 的 Tensor Core 产品路径分离。已发布模型：`Hybrid-Sensitivity-Weighted-Quantization-Z-Image-Hybrid-ConvRot-NVFP4`。README 现已列出全部已发布的 HSWQ 包（SDXL ConvRot INT8 / SDXL ConvRot NVFP4 / Z Image ConvRot NVFP4）。
- 详情见 [发布说明 v3.4.1](v3.4.1.md)。

## Version 3.4.0

- **新增**：**SDXL ConvRot NVFP4 Blackwell Tensor Boost** — 仅在 `nodes/nvfp4/` 内对 SM >= 100（B200 / GB200、RTX 5090 / SM120）启用 Per-Weight CUDA Graph 自动分发（不影响 Z Image / INT8 / FP8 / 标准路径）。回放时消除 shape-shared 的权重 `.copy_()`；自适应 `M` 上限 16384；捕获 / 命中控制台日志与 `nvfp4_forward_stats()`（`blackwell_graph_hits`、`blackwell_tensor_boost_active`）。**HSWQ Sampler** 与 **HSWQ Ultimate SD Upscale** 上独立的 **`tensor_boost` BOOLEAN**（默认 OFF；Loader 无开关），经 `HSWQ_NVFP4_TENSORBOOST` / `HSWQ_NVFP4_CUDAGRAPH` 控制，OFF 时调用 `clear_nvfp4_cudagraphs()`，避免 USDU 分块时显存暴涨。**开启会使显存增加数 GB**（CUDA Graph arena）——放大 / Tensor Boost 余量推荐 **RTX 5090 32 GB+**；采样器路径 **16 GB+**。文档：`md/HSWQ_SDXL_NVFP4_BLACKWELL_ACCELERATION_GUIDE.md`。
- 详情见 [发布说明 v3.4.0](v3.4.0.md)。

## Version 3.3.9

- **ComfyUI 0.30.2 兼容性 & Krea2 parity 污染修复**（commits `21792a8`..`ecd6bc0`）：
  - **性能**: Krea2 ConvRot INT8 GPU 缓存 Hadamard 矩阵（`native_convert_int8.get_hadamard_on_device`）、全模型 INT8/SVDQ 扫描 200 模块提前退出、`mixed_precision_ops` 重入守卫、`disabled` set 归一化。
  - **性能 / 显存**: ZI NVFP4 `load_models_gpu` bake 钩子快速跳过（无 patches + 无 baked keys -> 跳过；非 dynamic 模型 -> 跳过），降低每次 GPU load 时全量诊断导致的显存压力。
  - **性能**: Krea2 ConvRot INT8 多次运行逐步恶化（1 次 ~4s/step，2 次 4s->16s->22s->26s/step）**已修复**。根因：Z Image `comfy_parity` 包装器残留在 `mixed_precision_ops` / `_load_quantized_module` 上，导致 Krea2 INT8 ConvRot 层被标记 `_hswq_int8_convrot` 并在每个 Linear 上安装 `forward_parity`（在线 Hadamard act rotate）-> 每步不必要的旋转 -> CUDA 碎片逐次累积。修复：在 Krea2 纯 stock 加载前调用 `_clear_zimage_parity_contamination_for_sdxl()`（与 SDXL 路径一致）。
  - **兼容**: `Parameter.data` 解包适配 ComfyUI 0.30.2 延迟权重表示、`comfy.weight_adapter.lora` 导入回退、`calculate_weight` `intermediate_dtype` 默认 = `torch.float32`、`LowVramPatch.__call__` `original_weights` 参数、`state_dict` `extra_quant_params`。
  - **文档**: 技术解说 `md/HSWQ_COMFYUI_0_30_2_COMPATIBILITY_FIX_GUIDE.md` 覆盖所有根因、修复与验证。
- 详情见 [发布说明 v3.3.9](v3.3.9.md)。

## Version 3.3.8

- **新增**：**HSWQ Sampler** `clip_perfect_offload (Krea2 only)` 开关 —— 在采样前释放 Krea2 文本编码器（从 `current_loaded_models` 丢弃其 patcher），在紧张显存的显卡上达到与基准一致的显存占用。双向限定 Krea2：通过 loader 标记 `_hswq_is_krea2` 与精确的 `comfy.text_encoders.krea2` 模块身份识别（不靠类名猜测）；默认关闭、严格布尔读取、绝不调用任何全局分配器操作，任何失败都会被捕获，运行绝不中断。UI 控件现显示 `(Krea2 only)` 范围标记。文档：中英 README 节点说明与新增 `md/HSWQ_KREA2_TE_OFFLOAD_GUIDE.md`。
- 详情见 [Release Notes v3.3.8](v3.3.8.md)。

## Version 3.3.7

- **修复 / 更改（许可与来源说明）**：清除残留的 Apache-2.0 表述，使本加载器仓库统一为 **GPL-3.0**；明确上游 **HSWQ**（[Hybrid-Sensitivity-Weighted-Quantization](https://github.com/ussoewwin/Hybrid-Sensitivity-Weighted-Quantization)）仍为 **AGPL-3.0**，与本包许可分离。重写 README / zhmd 中 **USDU**、**Torch Compile（KJNodes）**、**Batched Detailer（Impact Pack）** 的来源说明（去掉 “copy” 类措辞）。Batched Detailer 现于 `nodes/batched_detailer_lib/` 内嵌辅助代码，运行时**不需要**安装 Impact Pack，同时保留 GPL 归属声明。
- 详情见 [Release Notes v3.3.7](v3.3.7.md)。

## Version 3.3.6

- **新增 / 修复**：**HSWQ Torch Compile** 节点（`HSWQTorchCompileModel`）—— 使用 ComfyUI `set_torch_compile_wrapper`，不依赖 KJNodes；强制 `compile_threads=1` 与 `worker_start_method=subprocess`，避免 SeedVR2 / `utils.install_util` 的 spawn 崩溃；默认 inductor + `max-autotune-no-cudagraphs`。**ZI INT8 peel**：`peel_non_product_nvfp4_ops` 在 PRODUCT NVFP4 load 下层为外来 INT8 / ZI protect 时继续剥离，使 Z Image 之后 SDXL INT8 仍可存活。文档：中英 README 节点说明、技术指南、去掉 BETA 标记。
- 详情见 [Release Notes v3.3.6](v3.3.6.md)。

## Version 3.3.5

- **修复 / 更改**：v3.3.4 之后的 Z Image ConvRot NVFP4 大规模加固 —— 将 Z Image 剥离到专用 `nodes/zimage_nvfp4`（不再与 SDXL `nodes/nvfp4` Tensor Core 产品路径共有实现）；下拉项分离为 **`Z Image ConvRot NVFP4`** 与 SDXL **`ConvRot NVFP4`**，并据此分支 Dynamic VRAM LoRA bake；回到 SDXL INT8 / SDXL ConvRot NVFP4 时清除 Z Image 留下的 **comfy_parity** load overlay、就地 Linear bake（**VER=8**）以及 INT8-protect 武装残留，避免 SDXL → Z Image → SDXL 后的椒盐噪声、LoRA 失效与全噪声粘连。
- 详情见 [Release Notes v3.3.5](v3.3.5.md)。

## Version 3.3.4

- **修复**：Z Image / ZIT **ConvRot NVFP4** / INT8 protect —— **Distorch** purge 后，模块本地 `_hswq_nvfp4_parity_H` 的复用判定弱于全局 `_tensor_storage_ok` → **第 2 次及之后**画质劣化。parity 现共用 `_tensor_storage_ok`。
- 详情见 [Release Notes v3.3.4](v3.3.4.md)。

## Version 3.3.3

- **修复**：Z Image 混合包（**ConvRot NVFP4** + **ConvRot INT8 protect**）—— Dynamic VRAM 下 LoRA bake 现覆盖 **两系** Linear。INT8 protect 按 Conv2d 同型武装（清除 kitchen `Params.convrot`，requant 后保持 False）；二段 bake + pass-delta EVIDENCE（`NVFP4_LORA_BAKE_*` / `INT8_PROTECT_LORA_BAKE_*`），protect 层上残留的 LowVramPatch 不再导致 LoRA 无效或噪声。
- 详情见 [Release Notes v3.3.3](v3.3.3.md)。

## Version 3.3.2

- **修复**：Z Image / ZIT **ConvRot NVFP4** 在 **DistOrch VRAM purge 后的第 2 次生成**出现椒盐噪声。INT8 decode wrap 会丢掉 NVFP4 stack 标记，后续“upgrade”又把 Tensor Core 产品路径叠到 Comfy parity 之上；DistOrch refresh 只剥掉 TC 层，重载后留下 **双重在线 act rotate**。现于 INT8 wrap 中保留标记，parity refresh 不再二次武装 rotate。
- 详情见 [Release Notes v3.3.2](v3.3.2.md)。

## Version 3.3.1

- **新增**：Z Image / ZIT **ConvRot NVFP4** 支持，经 **HSWQ ConvRot INT8/ConvRot NVFP4 UNet Loader**（`weight_dtype`：`ConvRot NVFP4`，或带 NVFP4 自动检测的 `default`）。采用与 bench 对齐的 Comfy parity 路径（stock MixedPrecision GEMM + 在线 act rotate），实现位于 `nodes/zimage_nvfp4`；覆盖 NVFP4 + INT8 protect 混合包与 Dynamic VRAM LoRA bake，**不是** SDXL Checkpoint Loader 的 Tensor Core 产品路径。**仅支持经 [Hybrid-Sensitivity-Weighted-Quantization](https://github.com/ussoewwin/Hybrid-Sensitivity-Weighted-Quantization) 量化的模型。**
- 详情见 [Release Notes v3.3.1](v3.3.1.md)。

## Version 3.3.0

- **更改**：其余 ComfyUI 节点 class ID 由 Nunchaku 前缀统一为 HSWQ 前缀（`HSWQSaveImage`、`HSWQCheckpointLoaderSDXL`、`HSWQSDXLLoraStackV3`、`HSWQZImageDiTLoader`，以及相关 JS hooks）。
- 详情见 [Release Notes v3.3.0](v3.3.0.md)。

## Version 3.2.9

- **更改**：更新 `pyproject.toml` 的 `[project].name`，使其与新仓库身份一致，ComfyUI 注册表分类显示为 **comfyui-hswq-loader-and-tools**。
- **更改**：以更正后的项目名称向 ComfyUI 重新注册本节点包。
- 详情见 [Release Notes v3.2.9](v3.2.9.md)。

## Version 3.2.8

- **更改**：仓库重命名为 **ComfyUI-HSWQ-Loader-and-Tools**。
- **更改**：节点由 **HSWQ&Nunchaku Ultimate SD Upscale** 重命名为 **HSWQ Ultimate SD Upscale**（包括类名、ID 与标题）。
- 详情见 [Release Notes v3.2.8](v3.2.8.md)。

## Version 3.2.7

- **移除**：节点内 INT8 W8A8 Triton Linear 加速（Plan B）—— 融合内核、`install.py` 的 Triton 阶段以及 **Triton accelerate** UI 开关。INT8 Linear 速度改由 ComfyUI + `comfy_kitchen`（`int8_linear`：cuda → triton → eager）负责。本扩展仅保留 INT8 加载兼容补丁（Conv2d / LoRA / ControlLora / handoff）。
- 详情见 [Release Notes v3.2.7](v3.2.7.md)。

## Version 3.2.6

- **新增**：面向 HSWQ INT8 加载器的公开 INT8 W8A8 Triton Linear 加速（Plan B）—— 融合的逐行激活量化 → INT8 GEMM → 反量化，无需依赖 Comfy `--enable-triton-backend`；`install.py` 中内置 Windows/Linux Triton 安装；UI 开关 **Triton accelerate**；分块逐行量化，使宽层（如 K=10240）仍可走融合路径。
- 详情见 [Release Notes v3.2.6](v3.2.6.md)。

## Version 3.2.5

- **修复**：在过时的便携 / 内嵌 Python 环境下 `requirements.txt` 安装失败 —— 一个无 wheel 的传递性源码依赖（`facexlib` 拉取的 `filterpy`）强制进行源码构建，由于环境自带旧版 `setuptools`，在 Python 3.12+ 上因 `AttributeError: module 'pkgutil' has no attribute 'ImpImporter'` 而崩溃。新增的 `install.py` 会在安装 `requirements.txt` 前升级 `pip` / `setuptools` / `wheel`，使 ComfyUI-Manager 的安装/更新先修复构建工具，旧源码构建得以成功。
- 详情见 [Release Notes v3.2.5](v3.2.5.md)。

## Version 3.2.4

- **修复**：SDXL LoRA 型 ControlNet（如 `anytest`）在 INT8 量化下输出全黑 —— `ControlLora.pre_run` 通过 `diffusion_model.state_dict()` 借用 INT8 基础 UNet 权重，而该接口返回的是被扁平化的原始 `int8`/`uint8` 张量而非 `QuantizedTensor`，导致借用的权重未被反量化。补丁拦截该 `state_dict()` 并即时对 INT8 基础权重进行反量化（全权重 ControlNet 如 `canny` 不受影响；FP8 下不会出现该问题）。
- 详情见 [Release Notes v3.2.4](v3.2.4.md)。

## Version 3.2.3

- **新增**：**HSWQ Sampler** —— 与标准 ComfyUI KSampler 行为完全一致的等效节点，但在安装了 [RES4LYF](https://github.com/ClownsharkBatwing/RES4LYF) 时会自动加入其全部 samplers 与 schedulers。它复刻了 Forge 的动态 sampler 生成逻辑，使完整的 Runge-Kutta（`rk_beta`）sampler 家族在原生 ComfyUI 中保持可选且可运行。
- 详情见 [Release Notes v3.2.3](v3.2.3.md)。

## Version 3.2.2

- **修复**：非 SVDQ 加载（包括 SDXL INT8 普通生成）时 INT8→Nunchaku VRAM handoff 误判 —— SVDQ 检测不再使用单纯的 `"nunchaku" in __module__`（本扩展的 INT8 Conv2d 路径包含该子串）；handoff `_VER = 10` 仅在 BaseModel 上存在真正的 Nunchaku SVDQ 时启用，原生 comfy_quant INT8（任意架构）从不启用 handoff。
- 详情见 [Release Notes v3.2.2](v3.2.2.md)。

## Version 3.2.1

- **修复**：INT8 HSWQ（Dynamic VRAM）→ Nunchaku SVDQ 共存 Abort —— LowVramPatch 与 Dynamic LoRA bake 仅限于 `comfy.quant_ops.QuantizedTensor`（绝不针对裸 `torch.int8`）；在 SVDQ 加载前使用单向 VRAM handoff `detach(unpatch_all=True)`。
- **移除**：再次重新引入 **HSWQ Pin Buffer Cache**（Abort 修复并不需要；AIMDO HostBuffer 之后 Detailer 作用域的 pin 池化依然过时）。
- **文档**：重写 `md/HSWQ_INT8_NUNCHAKU_COEXISTENCE_GUIDE.md`，记录经核实的 Abort 原因与 PinCache 相关性。
- 详情见 [Release Notes v3.2.1](v3.2.1.md)。

## Version 3.2.0

- **移除**：**HSWQ Pin Buffer Cache**（`nodes/hswq_pin_cache.py` 及 Detailer `hswq_pin_cache_scope`）—— 在 ComfyUI Dynamic VRAM / AIMDO `HostBuffer` 更新后已冗余（不存在 `unpin` 路径的抖动）。保留 Batched Detailer 三阶段流程；使用原生 ComfyUI pin 行为。
- **更改**：SDXL checkpoint 加载器节点的显示标题强制改为 **HSWQ Checkpoint Loader (SDXL)**。
- 详情见 [Release Notes v3.2.0](v3.2.0.md)。

## Version 3.1.9

- **新增**：面向 SDXL 检查点的原生 **comfy_quant INT8**（`int8_tensorwise`）加载路径 —— **HSWQ FP8/INT8 Loader (VRAM Opt)** 自动检测 INT8 与 Scaled FP8；**HSWQ FP8 E4M3 UNet Loader** 增加 `int8_tensorwise` / 自动检测。扩展侧提供 Conv2d 量化支持以及 Dynamic VRAM 下的 INT8 安全 LoRA bake。
- 详情见 [Release Notes v3.1.9](v3.1.9.md)。

## Version 3.1.8

- **新增**：**HSWQ Save Image**（`NunchakuSaveImage`）—— 将 `IMAGE` 输出保存为 PNG 或 JPG（选择 JPG 时可设置 JPEG 质量）。
- **新增**：**Nunchaku Ultimate SD Upscale** —— `upscale_by` 下拉框带有 **Auto** 模式与 `target_height`（默认 4320），可由输入高度推导放大倍率；固定倍率 0.05–4.00 仍然可用。
- 详情见 [Release Notes v3.1.8](v3.1.8.md)。

## Version 3.1.7

- **修复**：关键性修复 —— 在与 Lumina/HunYuan-DiT 架构配合使用时，`NunchakuUltimateSDUpscale` 出现严重输出噪声与 `RuntimeError`。已修正 conditioning 张量切片逻辑，可从拼接张量中精确提取 T5/LLM 特征。
- 详情见 [Release Notes v3.1.7](v3.1.7.md)。

## Version 3.1.3

- **修复**：针对 `NunchakuUltimateSDUpscale` 中 `RuntimeError` 的临时绕过方案 —— 近期 ComfyUI 核心变更会沿特征维度（例如由 2560 变为 7680）拼接多编码器 conditioning，影响基于 Lumina/HunYuan 的模型。已在采样前加入自动检测与截断。
- 详情见 [Release Notes v3.1.3](v3.1.3.md)。

## Version 3.1.2

- **修复**：Pin Buffer Cache（对 `comfy.pinned_memory.pin_memory` / `unpin_memory` 的 monkey-patch）仅在运行 `HSWQ Batched Detailer (SEGS)` 时启用。在 Detailer SEGS 之外，扩展会回落到 ComfyUI 原生 pin/unpin 行为，避免对其他节点/工作流产生副作用。

## Version 3.1.1

- **修复**：Bug 修复与更正（加载器注册、zimage 模型处理、USDU crop 模型补丁）。
- 详情见 [Release Notes v3.1.1](v3.1.1.md)。

## Version 3.1.0

- **新增** 两个节点：
  - **HSWQ FP8 E4M3 UNet Loader**（`HSWQFP8E4M3UNetLoader`）—— 面向 HSWQ FP8 E4M3 模型的标准 UNet 加载器；扩展还安装 Pin Buffer Cache，降低 Dynamic VRAM Loading 下的 `cudaHostRegister`/`cudaHostUnregister` 开销。
  - **HSWQ Batched Detailer (SEGS)** —— Detailer (SEGS) 风格节点，以三阶段运行 VAE 编码 → UNet 采样 → VAE 解码（先全部编码、再全部采样、最后全部解码），最大程度减少模型切换，提升 Dynamic VRAM Loading 下的性能。
- 详情见 [Release Notes v3.1.0](v3.1.0.md)。

## Version 3.0.2

- **README**：更新 FP8 (fp8e4m3) 与 torch.compile 小节 —— 用途（将本节点与 FP8 和 torch.compile 一起使用）以及补丁说明。
- 详情见 [Release Notes v3.0.2](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/3.0.2)。

## Version 3.0.0

- **破坏性**：与 SDXL SVDQ 弃用保持一致（见顶部 IMPORTANT NOTICE）。节点注册缩减为以下三个：
  - **Nunchaku-ussoewwin SDXL Integrated Loader**（Checkpoint Loader 风格：单个检查点）
  - **Nunchaku-ussoewwin SDXL DiT Loader (DualCLIP)**（UNet + CLIP 来自不同文件）
  - **Nunchaku Ultimate SD Upscale**
- 从注册中**移除**（不再出现在 ComfyUI 中）：
  - Nunchaku-ussoewwin Z-Image-Turbo DiT Loader
  - Nunchaku-ussoewwin SDXL LoRA Stack V3
  - Nunchaku Apply First Block Cache Patch Advanced
- 未来的 SDXL 工作流在适用时应使用 fp8e4m3 与标准 ComfyUI 加载器。

## Version 2.6.6

- **修复**：修复了导致 prompt 执行崩溃的 `AttributeError: 'Logger' object has no attribute 'mgpu_mm_log'` 错误。在 `model_management_mgpu.py`、`device_utils.py` 与 `wrappers.py` 中将所有 `logger.mgpu_mm_log()` 替换为 `logger.info()`。

## Version 2.6.3

- 新增 **Checkpoint Loader (SDXL)** 节点
  - 从标准 SDXL 检查点加载 MODEL 与 CLIP，可选设备选择，支持 FP8 精度
- Nunchaku SDXL SVDQ（4-bit）开发停止；更新仓库状态（见顶部 IMPORTANT NOTICE）
- 详情见 [Release Notes v2.6.3](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/2.6.3)

## Version 2.6.2

- 修复 NunchakuUltimateSDUpscale 在 Nunchaku 1.2.0 下的节点注册问题
  - 改进 INPUT_TYPES 的错误处理，防止节点注册失败
  - 节点独立运行：使用内置的 `usdu_bundle`，不依赖 ComfyUI_UltimateSDUpscale
  - 详情见 [Issue #2](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/issues/2)
- 详情见 [Release Notes v2.6.2](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/2.6.2)

## Version 2.6.1

- 优化 SDXL 模型的 LoRA 处理性能
- 详情见 [Release Notes v2.6.1](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/2.6.1)

## Version 2.6

- 修复 SDXL 模型的 ControlNet 支持（OpenPose、Depth、Canny 等）
- 详情见 [Release Notes v2.6](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/2.6)

## Version 2.5

- 新增 SDXL Integrated Loader 节点，用于统一检查点加载
  - 支持从单个检查点文件同时加载 UNet 和 CLIP
  - 内置 Flash Attention 2 支持（默认开启）
  - 从检查点键自动检测模型配置
- 重组节点文档顺序
- 更新 SDXL DiT Loader，加入面向高级用户的警告
- 详情见 [Release Notes v2.5](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/2.5)

## Version 2.4

- 为 SDXL DiT Loader 新增 Flash Attention 2 支持
  - 可选加速功能，默认开启
  - 自动对所有 attention 层应用 FA2（SDXL 模型中通常为 140 层）
  - 需要在环境中安装 Flash Attention 2
  - 如需要可通过 `enable_fa2` 参数关闭
- 更新 SDXL DiT Loader 节点截图
- 详情见 [Release Notes v2.4](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/2.4)

## Version 2.3

- 新增带有改进色彩归一化的 Nunchaku Ultimate SD Upscale 节点
- 改进 First Block Cache，加入残差注入以提升质量
- 修复 Nunchaku SDXL VAE 输出的 USDU 色彩归一化
- 修复模块引用分离，防止数据丢失
- 使用融合内核优化缓存相似度计算
- 为 SDXL DiT Loader 新增 Flash Attention 2 支持（可选，默认开启）
- 详情见 [Release Notes v2.3](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/2.3)

## Version 2.2

- 为 Nunchaku SDXL 模型新增 First Block Cache 功能
- 详情见 [Release Notes v2.2](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/releases/tag/2.2)

## Version 2.1

- 发布 LoRA Loader 技术文档
- 详情见 [Release Notes v2.1](https://github.com/ussoewwin/ComfyUI-nunchaku-unofficial-z-image-turbo-loader/releases/tag/2.1)

## Version 2.0

- 新增 SDXL DIT Loader 支持
- 新增 SDXL LoRA 支持
- 新增 SDXL 模型的 ControlNet 支持
- 详情见 [Release Notes v2.0](https://github.com/ussoewwin/ComfyUI-nunchaku-unofficial-z-image-turbo-loader/releases/tag/2.0)

## Version 1.1

- 为 Z-Image-Turbo 模型新增 Diffsynth ControlNet 支持
  - 注意：无法与标准 model patch loader 配合工作。需要作者开发的自定义节点。
- 详情见 [Release Notes v1.1](https://github.com/ussoewwin/ComfyUI-nunchaku-unofficial-z-image-turbo-loader/releases/tag/1.1)

## 2025-12-25

- 通过改进带更好路径解析的替代导入方式，修复 `NunchakuZImageDiTLoader` 节点的导入错误（见 [Issue #1](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools/issues/1)）

