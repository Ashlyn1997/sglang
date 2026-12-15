# 执行日志: Nemotron-3-Embed-1B-BF16

## Step 0 - 初始化 @ 2026-12-12_04:26:49

- 创建目录: input/, output/, logs/, logs/agent_calls/, data/
- 创建文件: adapter_state.json, task_plan.md, findings.md, progress.md, input/input_params.json

## Step 1 - 收集上下文 @ 2026-12-13

- 完成环境审计；确认 Python、torch、torch_npu 和 transformers 环境可用。
- 确认目标设备为 1 张 Ascend910B3，工作区可用空间约 2.11 GB。
- 确认主仓路径和 Python 包路径。
- 未发现本地 `nvidia/Nemotron-3-Embed-1B-BF16` 配置缓存，因此进入 Step 2 前需下载或挂载模型。

## 迁移到上游 SGLang 仓库 @ 2026-12-13

- 确认 `/workspace/ascend_sglang_dev/sglang` 为目标仓库；该仓库分支 `feat/nemotron3-embed-ascend-a3` 已基于最新主分支。
- 核对后发现目标仓库已包含完整 Nemotron3-Embed 实现和参考测试，未复制旧 Ascend 分支的整个文件。
- 在目标仓库测试中新增 `register_npu_ci(full-test-1-npu-a3)` 和 BF16 NPU 对照用例。
- FP32 NPU 测试启动时被 `sgl_kernel_npu.operators.attention` 缺失阻塞；已确认本地包为 `2026.5.1`，缺少该模块。

## Step 4 - 适配代码确认 @ 2026-12-13

- 核对目标仓库核心 Nemotron3 实现、配置识别和模型 override 均已存在。
- 未覆盖或复制旧 Ascend 仓库文件；目标仓库保持最小改动。
- 新增 NPU CI 和 BF16 NPU 测试入口。

## 当前交付物 @ 2026-12-13

- 已生成复现脚本：`test_nemotron3_npu.sh`
- 已生成部分精度报告：`accuracy_report.md`
- 目标仓库实际改动为 1 个测试文件，共 13 行新增、1 行替换。

## 实验目录同步 @ 2026-12-14

- 以 SGLang 仓库内的 `nemotron3-embed-npu-workspace/` 为准，保留开发机验证历史。
- 修复测试中已提交的合并冲突标记，保留 A3 nightly 注册及 Native SDPA、FIA 对照。
- 小模型脚本从自身位置定位仓库，真实权重脚本复用小模型入口。精度报告统一放在实验目录根部。

## A2 小模型重试 @ 2026-12-14

- 将 `/usr/local/python3.11.15/bin` 加入 `PATH` 后，测试生成了小模型 checkpoint。Native SDPA 和 FIA 均在导入 `sgl_kernel_npu.operators.attention` 时退出，推理尚未开始。
- 同一容器从 `/tmp` 加载镜像自带的 `/sgl-workspace/sglang` 时，`Engine` 导入通过，确认现有依赖可用于镜像自带的 SGLang。

## A2 小模型回归通过 @ 2026-12-14

- 使用 CANN 9.0、源码构建的 kernel 子集和 `/workspace/nemotron-a2-runtime`，通过 Native SDPA 与 FIA 的两组 BF16 小模型对照。
- unittest 最终结果为 `Ran 1 test in 102.963s`、`OK`。正式权重及 A3 验证仍待执行。

## A2 真实权重对照通过 @ 2026-12-15

- 开发机重启后在 910B2 验证设备访问。SSH 会话加载 CANN Toolkit 和 ATB 环境后完成真实权重推理。
- 固定 token IDs 排除了分词因素。用修订后的比较脚本复跑，Native SDPA 和 FIA 均达到 NVIDIA 公开 CUDA BF16 分数、Top-1、范数、倒序和跨批次一致性判据。
- 原结果与修订后结果分开记录。实测矩阵和诊断已同步至 `output/a2_910b2_20261215_results.json`，A3 正式验收待执行。

## A2 验证收口 @ 2026-12-15

- 根据当前设备条件，本轮验证止于已通过的 A2 小模型和真实权重对照。原任务的 A3 条款记录为未验证。
- 核对上游 PR #54791 仍开放，改动覆盖相同的 Ascend attention 后端和 Nemotron 回归测试，上游合入待协调。
