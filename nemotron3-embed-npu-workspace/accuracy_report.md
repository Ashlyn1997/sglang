# Nemotron-3-Embed Ascend NPU 精度报告

## 环境

- 模型：`nvidia/Nemotron-3-Embed-1B-BF16`
- 开发机：Ascend 910B3（A2）
- 正式验收设备：Ascend A3，待验证
- A2 验证环境：CANN 9.0.0、Python 3.11.15、PyTorch 2.10.0+cpu、torch_npu 2.10.0、Transformers 5.19.0
- A2 内核包：从 `2026.11.0.post18` 源码为 `arch 2201` 构建的 `shm_allocator,apply_token_bitmask` 子集，安装在 `/workspace/nemotron-a2-runtime`
- 目标仓库：`/workspace/ascend_sglang_dev/sglang`
- 分支：`feat/nemotron3-embed-ascend-a3`

## 实现

目标仓库已包含 `EmbeddingNemotron3Model`、ENCODER_ONLY attention、FP32 mean pooling 和 normalization 实现，并已有 HF 对照测试。未复制旧 Ascend 仓库的整份实现。

## 新增 NPU 测试

- 在原 GPU/HF 对照测试中注册 `full-test-1-npu-a3`。
- BF16/NPU 对照用例分别运行 Native SDPA 和 FIA，检查变长打包、padding mask 对照、批次重排和 L2 归一化。
- 复现脚本：`test_nemotron3_npu.sh`

## 当前结果

- FP32 torch-native tiny 模型测试：已启动，但在环境导入阶段被阻塞。
- BF16 NPU 小模型回归（A2，2026-12-14）：**通过**。`test_bf16_ascend_matches_hf` 内的 Native SDPA 与 FIA 两个子用例均通过，首次输出 `Ran 1 test in 102.963s` 和 `OK`。提交 `8710c4340` 的复现运行再次通过，耗时 54.652 秒。这是随机小模型对照结果，真实 1B 权重精度待测。
- A2 环境对照：同一容器从 `/tmp` 启动时，Python 加载了镜像自带的 `/sgl-workspace/sglang/python/sglang/__init__.py`，成功导入 `Engine`。镜像自带的 SGLang `f308abc052` 缺少 `nemotron3_embedding.py`。切到实验分支源码时出现上述导入错误。
- 真实权重精度对照：复现运行传入示例占位路径，两个模式均在解析模型位置时退出，未加载真实权重。复现脚本已增加输入检查，在运行小模型前验证本地模型目录和 CUDA JSON 路径。
- A2 掉线后的重试：小模型生成了 checkpoint 并进入 Engine 初始化。两条路径均在 `halDeviceOpen` 打开逻辑设备 0 时失败，随后 `aclrtGetMemInfo` 返回 `107002`。该次运行未进入推理，待确认设备映射与运行时可用性。
- 重连容器可加载 `/workspace/nemotron-a2-runtime` 中的 Transformers 5.19.0 和自编译 kernel。`npu-smi` 显示 910B3 的物理编号为 4，容器存在 `/dev/davinci4`，TorchNPU 枚举到 1 张卡。脱离 SGLang 的 `torch.npu.set_device(0)` 仍在 `halDeviceOpen` 失败并返回 `507033`。

## A2 环境适配记录

镜像预装的 `sgl_kernel_npu==2026.5.1` 缺少目标仓库要求的模块：

`sgl_kernel_npu.operators.attention`

因此测试在加载 SGLang 引擎时失败；阻塞发生于 NPU kernel 包与目标仓库版本不匹配，不是 Nemotron 精度断言失败。

本机已核验官方 `2026.9.0` 的 910B/aarch64/Python 3.11/CANN 9.0 ZIP，SHA-256 匹配。主 wheel 的 attention 文件使用 `sgl_kernel_npu/attention/` 目录，缺少当前分支所需的 `sgl_kernel_npu/operators/attention`，因此排除该构建。

本机和 A2 容器均核验了官方 `2026.11.0.post18` 的 Torch 2.10/Python 3.12/CANN 9.1/aarch64 ZIP，SHA-256 匹配。内含的 `cp312-cp312-linux_aarch64` 主 wheel 为 `arch 2201`，公开导出 `sgl_kernel_npu.operators.attention.attention_update`。A2 容器报告 `python3.12: command not found`，安装命令未执行。该 wheel 仅完成静态核验。

在 A2 上使用现有 CANN 9.0 / Python 3.11 从 `2026.11.0.post18` 源码全量构建 `arch 2201`。编译 `scatter_nd_update_hp` 的 tiling 代码时找不到 `op_common/log/log.h`，未产出 wheel。Nemotron dense KV 写入调用 `scatter_nd_update_` 的默认实现，所查候选包的默认实现调用 `torch_npu.npu_scatter_nd_update_`。可尝试构建仅包含 `shm_allocator` 的原生算子子集，保留 Python API 以继续小模型预验证。

HOST-only 子集 `shm_allocator` 已成功编译并生成临时 `.run`。构建脚本在 wheel 打包前为无 AI Core 算子的安装包追加 `--force`，而当前工具链生成的安装器不接受该参数。待试 `shm_allocator,apply_token_bitmask` 子集，使用 AI Core 算子包的暂存路径。

`shm_allocator,apply_token_bitmask` 子集已完成原生包构建及暂存。Torch 扩展已检测到 Python 3.11.15 和现有 PyTorch，进入 C++ 编译；当前日志尚无 wheel 产物或 NPU 推理结果。

随后在 A2 的 `/workspace/nemotron-a2-venv` 成功加载子集 wheel，并验证 `attention_update` 可以导入。两条小模型用例重试后进入 Engine 导入链的多模态缓存模块，因为缺少 Python 依赖 `blake3` 停止，尚未开始推理。

离线安装 `blake3==1.0.8` 后，Engine 导入推进至 `exact_gpu_image_preprocess.py`，因镜像继承的 Transformers 缺少 `transformers.models.glm5_next` 停止。当前分支的 `python/pyproject_npu.toml` 固定 `transformers==5.19.0`，需要用该版本及其匹配依赖在隔离环境中复测。

使用 `/workspace/nemotron-a2-runtime` 离线安装 Transformers 5.19.0 及其依赖后，已确认加载的是实验分支源码，`Engine` 导入通过。小模型进入进程组初始化和权重加载，权重文件加载完成。当前日志尚未包含 unittest 最终结果。

## 精度对照

| 实测项目 | 独立 CUDA FP32 | A3 BF16 Native SDPA | A3 BF16 FIA |
|---|---|---|---|
| 设备型号和软件版本 | 待测 | 待测 | 待测 |
| 逐文本 embedding 及检索分数 | 待测 | 待测 | 待测 |
| 相对 CUDA 最小 cosine（阈值 ≥ 0.999） | 基准 | 待测 | 待测 |
| 最大 L2 范数误差（阈值 ≤ 1e-5） | 基准 | 待测 | 待测 |
| 批次倒序和单条推理的最大绝对差（阈值 ≤ 1e-5） | — | 待测 | 待测 |
| Query → passage 的 Top-1 与 CUDA 一致 | 基准 | 待测 | 待测 |

相关上游 PR #54791 报告了 Ascend **A2** 对同型号权重的结果。其 Native SDPA 和 FIA 路径相对 CPU FP32 的最小 cosine 分别为 0.999955 和 0.999957，相对其 CUDA 参考的最大绝对误差分别为 0.008661 和 0.008629。该 PR 使用了自己的输入集。 [sgl-project/sglang#54791](https://github.com/sgl-project/sglang/pull/54791)

## 复现

从 SGLang 仓库根目录运行 A2 或 A3 小模型测试。

```bash
bash nemotron3-embed-npu-workspace/test_nemotron3_npu.sh
```

真实权重精度对照需在 CUDA 和 NPU 使用同一模型快照。先在 CUDA 主机运行：

```bash
python3 nemotron3-embed-npu-workspace/output/check_nemotron3_npu_accuracy.py \
  /path/to/Nemotron-3-Embed-1B-BF16 --cuda-reference --output cuda_fp32_reference.json
```

将基线 JSON 同步到 NPU 主机，再从仓库根目录运行。将下面两个 `/path/to/` 示例替换为实际模型快照目录与 CUDA 基线文件路径。能连通 Hugging Face 时，也可使用模型仓库 ID `nvidia/Nemotron-3-Embed-1B-BF16`，并在两端指定同一 revision。

```bash
bash nemotron3-embed-npu-workspace/output/run_a3_nemotron3_embedding.sh \
  /path/to/Nemotron-3-Embed-1B-BF16 /path/to/cuda_fp32_reference.json
```

运行结果保存在 `nemotron3-embed-npu-workspace/output/`。脚本可用于 A2 预验证和 A3 正式验收，记录的设备以 `npu-smi.txt` 为准。

### 使用 NVIDIA 公开 CUDA 分数

没有 CUDA 主机时，可以用 [NVIDIA 模型卡的 Transformers 示例](https://huggingface.co/nvidia/Nemotron-3-Embed-1B-BF16#transformers)评估真实权重。下载原始 `README.md` 后，脚本读取同一组四个查询、四份文档以及公开的 BF16 相似度矩阵，保留示例输入里的换行。该模式对比矩阵最大绝对差、Top-1、归一化和批次一致性。矩阵误差阈值 `0.01` 是本实验设定，逐向量 CUDA FP32 cosine 需要独立的 CUDA 向量参考。

```bash
bash nemotron3-embed-npu-workspace/output/run_a3_nemotron3_embedding.sh \
  /workspace/Nemotron-3-Embed-1B-BF16 --nvidia-model-card /workspace/nemotron-nvidia-readme.md
```

## 待补充

- 真实权重下载或本地挂载
- 保存 A2 小模型完整日志，采集真实权重验证日志
- GPU/ModelScope 基准与 NPU 结果逐项对比
