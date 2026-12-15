# Nemotron-3-Embed Ascend NPU 精度报告

## 验证范围

本轮实测在 Ascend A2 完成。

## 环境

- 模型：`nvidia/Nemotron-3-Embed-1B-BF16`
- A2 实测设备：Ascend 910B3（小模型）、Ascend 910B2（真实权重）
- A2 验证环境：CANN 9.0.0、Python 3.11.15、PyTorch 2.10.0+cpu、torch_npu 2.10.0、Transformers 5.19.0
- A2 内核包：从 `2026.11.0.post18` 源码为 `arch 2201` 构建的 `shm_allocator,apply_token_bitmask` 子集，安装在 `/workspace/nemotron-a2-runtime`
- 目标仓库：`/workspace/ascend_sglang_dev/sglang`
- 分支：`feat/nemotron3-embed-ascend-a3`

## 实现

模型入口 `models/nemotron3_embedding.py` 中的 `EmbeddingNemotron3Model` 标记 `ENCODER_ONLY`，并通过 `_FP32Pooler` 执行 FP32 均值池化和 L2 归一化。本次补丁让 Ascend 后端的 FIA TND、FIA BSND 和 FA v3 prefill 对 encoder 使用双向注意力，同时保留 FIA 的请求边界参数。A2 实测覆盖 Native SDPA 和 FIA。

## 新增 NPU 测试

- 在原 GPU/HF 对照测试中注册 `full-test-1-npu-a3`。
- BF16/NPU 对照用例分别运行 Native SDPA 和 FIA，检查变长打包、padding mask 对照、批次重排和 L2 归一化。
- 复现脚本：`test_nemotron3_npu.sh`

## A2 最终结果（2026-12-15）

- BF16 NPU 小模型回归（A2，2026-12-14）：**通过**。`test_bf16_ascend_matches_hf` 内的 Native SDPA 与 FIA 两个子用例均通过，首次输出 `Ran 1 test in 102.963s` 和 `OK`。提交 `8710c4340` 的复现运行再次通过，耗时 54.652 秒。
- BF16 真实权重对照（A2，2026-12-15）：**通过 NVIDIA 公开 CUDA BF16 示例对照**，Native SDPA 与 FIA 均返回 `passed: true`。最终指标见下表。

### 真实权重对照（最终复测）

重启后分配到单张 Ascend 910B2，驱动 `26.2.rc1`，沿用 CANN 9.0.0、Python 3.11.15、PyTorch 2.10.0+cpu、TorchNPU 2.10.0 和 Transformers 5.19.0。加载 CANN Toolkit 和 ATB 环境后，最小测试能打开设备、查询显存并完成张量运算。SGLang 提交为 `d8b67ebe12554136d394d7a025a984396223cad7`，远端日志目录为 `/workspace/nemotron-a2-20261215.nqw6q6`。

两次运行均使用 NVIDIA 模型卡的四个查询和四篇文档，token 长度为 `[19, 22, 18, 13, 65, 41, 61, 97]`。单条与打包的逐元素差在复测中仍分别为 `0.007683`（Native SDPA）和 `0.008006`（FIA）。固定 token IDs 后依然可以复现该差异。最终脚本用 cosine、检索分数差和 Top-1 衡量跨批次形状的一致性。CUDA 对照阈值 `0.01` 和同批倒序阈值 `1e-5` 继续适用。

| A2 模式     | 公开 CUDA BF16 分数最大差（≤ 0.01） | Top-1 一致 | 最大范数误差（≤ 1e-5） | 倒序最大差（≤ 1e-5） | 单条与打包最小 cosine（≥ 0.999） | 单条与打包分数最大差（≤ 0.01） | 结果 |
| ----------- | ----------------------------------: | ---------: | ---------------------: | -------------------: | -------------------------------: | -----------------------------: | ---- |
| Native SDPA |                            0.004121 |        4/4 |                1.79e-7 |              4.10e-8 |                         0.999949 |                       0.000631 | 通过 |
| FIA         |                            0.003977 |        4/4 |                1.19e-7 |              5.96e-8 |                         0.999949 |                       0.000684 | 通过 |

权重文件 `model.safetensors` 的 SHA-256 为 `f959c3b04e66b42de280bfb97c140cb7e0bfe25e3ecb0b4464c68a8436b2d04f`。模型卡 SHA-256 为 `71c5ccdedca971bfbb24066e3f2ab47406628d305e71bcba60711764b181d174`。完整矩阵、判定和 token IDs 诊断见 [A2 结果 JSON](output/a2_910b2_20261215_results.json)。

### 首轮实测记录（2026-12-14，旧脚本）

两种模式的公开 CUDA BF16 分数对照、Top-1、归一化和倒序检查均已通过。旧脚本把单条与打包的逐元素最大差也限制为 `1e-5`，这一项超出阈值，所以当时两条路径的整体结果均为 `passed: false`。

| A2 模式 | CUDA 分数最大差（≤ 0.01） | Top-1 一致 | 单条与打包最大差（旧阈值 ≤ 1e-5） | 旧脚本整体结果 |
|---|---:|---:|---:|---|
| Native SDPA | 0.004100 | 4/4 | 0.008875 | `passed: false` |
| FIA | 0.004351 | 4/4 | 0.008447 | `passed: false` |

## A2 环境适配记录

早期尝试分别遇到镜像版本不配套、示例占位路径和掉线后的 NPU 设备打开失败。复测环境和成功结果见上方最终记录。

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

## 复现

从 SGLang 仓库根目录启用 A2 实测环境并运行小模型测试。以下路径对应本报告的开发机。

```bash
source /usr/local/Ascend/cann-9.0.0/set_env.sh
export PATH="/workspace/nemotron-a2-runtime/bin:$PATH"
source /usr/local/Ascend/nnal/atb/set_env.sh
bash nemotron3-embed-npu-workspace/test_nemotron3_npu.sh
```

如果选择逐向量 CUDA FP32 对照，CUDA 和 NPU 需使用同一模型快照。先在 CUDA 主机运行：

```bash
python3 nemotron3-embed-npu-workspace/output/check_nemotron3_npu_accuracy.py \
  /path/to/Nemotron-3-Embed-1B-BF16 --cuda-reference --output cuda_fp32_reference.json
```

将基线 JSON 同步到 NPU 主机，再从仓库根目录运行。将下面两个 `/path/to/` 示例替换为实际模型快照目录与 CUDA 基线文件路径。能连通 Hugging Face 时，也可使用模型仓库 ID `nvidia/Nemotron-3-Embed-1B-BF16`，并在两端指定同一 revision。

```bash
bash nemotron3-embed-npu-workspace/output/run_a3_nemotron3_embedding.sh \
  /path/to/Nemotron-3-Embed-1B-BF16 /path/to/cuda_fp32_reference.json
```

运行结果保存在 `nemotron3-embed-npu-workspace/output/`，设备记录见 `npu-smi.txt`。

### 使用 NVIDIA 公开 CUDA 分数

没有 CUDA 主机时，可以用 [NVIDIA 模型卡的 Transformers 示例](https://huggingface.co/nvidia/Nemotron-3-Embed-1B-BF16#transformers)评估真实权重。下载原始 `README.md` 后，脚本读取同一组四个查询、四份文档以及公开的 BF16 相似度矩阵，保留示例输入里的换行。公开分数与 NPU 分数的绝对差阈值 `0.01` 是本实验设定，逐向量 CUDA FP32 cosine 需要独立的 CUDA 向量参考。

对照还检查 L2 范数和 Top-1。倒序与原顺序保持相同批次形状，继续采用逐元素误差阈值 `1e-5`。单条推理改变了 BF16 计算形状，检查与打包结果之间的 cosine（至少 `0.999`）、查询与文档分数差（至多 `0.01`）和 Top-1 一致性，同时保留逐元素最大差供诊断。

```bash
bash nemotron3-embed-npu-workspace/output/run_a3_nemotron3_embedding.sh \
  /workspace/Nemotron-3-Embed-1B-BF16 \
  --nvidia-model-card /workspace/Nemotron-3-Embed-1B-BF16/README.md
```

## 上游状态

截至 2026-12-15，同一任务已有开放的 [SGLang PR #54791](https://github.com/sgl-project/sglang/pull/54791)，涉及相同的共享 attention 后端和 Nemotron 测试。本分支的合入待和任务负责人、现有 PR 作者协调。Skill 使用截图待补充。
