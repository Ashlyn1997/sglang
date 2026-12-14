# Nemotron-3-Embed Ascend NPU 精度报告

## 环境

- 模型：`nvidia/Nemotron-3-Embed-1B-BF16`
- 设备：Ascend 910B3
- torch_npu：2.10.0
- 目标仓库：`/workspace/ascend_sglang_dev/sglang`
- 分支：`feat/nemotron3-embed-ascend-a3`

## 实现

目标仓库已包含 `EmbeddingNemotron3Model`、ENCODER_ONLY attention、FP32 mean pooling 和 normalization 实现，并已有 HF 对照测试。未复制旧 Ascend 仓库的整份实现。

## 新增 NPU 测试

- 在原 GPU/HF 对照测试中注册 `full-test-1-npu-a3`。
- 新增 BF16/NPU 对照用例。
- 复现脚本：`test_nemotron3_npu.sh`

## 当前结果

- FP32 torch-native tiny 模型测试：已启动，但在环境导入阶段被阻塞。
- BF16 NPU tiny 模型测试：尚未执行。
- 真实权重精度对照：尚未执行。

## 阻塞项

当前环境安装的 `sgl_kernel_npu==2026.5.1` 缺少目标仓库要求的模块：

`sgl_kernel_npu.operators.attention`

因此测试在加载 SGLang 引擎时失败；阻塞发生于 NPU kernel 包与目标仓库版本不匹配，不是 Nemotron 精度断言失败。

## 待补充

- 匹配版本的 `sgl_kernel_npu`
- 真实权重下载或本地挂载
- Dummy 与真实权重验证日志
- GPU/ModelScope 基准与 NPU 结果逐项对比
