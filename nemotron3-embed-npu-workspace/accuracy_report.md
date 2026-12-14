# Nemotron-3-Embed Ascend NPU 精度报告

## 环境

- 模型：`nvidia/Nemotron-3-Embed-1B-BF16`
- 开发机：Ascend 910B3（A2）
- 正式验收设备：Ascend A3，待验证
- torch_npu：2.10.0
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
- BF16 NPU tiny 模型测试：尚未执行。
- 真实权重精度对照：尚未执行。

## 阻塞项

当前环境安装的 `sgl_kernel_npu==2026.5.1` 缺少目标仓库要求的模块：

`sgl_kernel_npu.operators.attention`

因此测试在加载 SGLang 引擎时失败；阻塞发生于 NPU kernel 包与目标仓库版本不匹配，不是 Nemotron 精度断言失败。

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

将基线 JSON 同步到 NPU 主机，再从仓库根目录运行：

```bash
bash nemotron3-embed-npu-workspace/output/run_a3_nemotron3_embedding.sh \
  /path/to/Nemotron-3-Embed-1B-BF16 /path/to/cuda_fp32_reference.json
```

运行结果保存在 `nemotron3-embed-npu-workspace/output/`。脚本可用于 A2 预验证和 A3 正式验收，记录的设备以 `npu-smi.txt` 为准。

## 待补充

- 匹配版本的 `sgl_kernel_npu`
- 真实权重下载或本地挂载
- Dummy 与真实权重验证日志
- GPU/ModelScope 基准与 NPU 结果逐项对比
