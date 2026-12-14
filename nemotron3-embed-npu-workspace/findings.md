# 研究发现: Nemotron-3-Embed-1B-BF16

> 2-Action 规则:每做 2 次 {Read/Grep/Glob/Bash} 必须更新这里。
> 这是跨 Step 持久化的短期记忆——上下文被压缩后,主流程通过 Read 这里恢复执行。

## 上下文摘要(每次更新放最新版,旧的下沉到下方)

- 已完成环境审计；Python 3.11.15、torch 2.10.0、torch_npu 2.10.0、transformers 5.8.1 可用。
- 当前环境检测到 1 张 Ascend910B3；宿主磁盘约 5 GB、可用约 2.11 GB；NPU 棁查结果为 ready。
- 目标模型尚未在本地 Hugging Face 缓存中找到；下一步需要下载/挂载配置与真实权重。
- 主仓为 `/workspace/ascend_sglang_dev/ascend-sglang`，SGLang Python 根目录为 `/workspace/ascend_sglang_dev/ascend-sglang/python`。
- 上游参考仓已包含 Nemotron-3-Embed 的支持实现和测试，适配时须先对比两个仓库，避免重复修改或冲突。

## 历史发现

### Step 0 - 初始化
- workspace: /workspace/ascend_sglang_dev/sglang/ascend-sglang/../nemotron3-embed-npu-workspace
- skill_dir: /workspace/ascend_sglang_dev/sglang/ascend-sglang/.agents/skills/sglang-npu-adapter/opencode/skills/sglang-npu-adapter
- model: Nemotron-3-Embed-1B-BF16 @ nvidia/Nemotron-3-Embed-1B-BF16

### Step 2 - 架构分析与参考实现审计
- 模型类型为 `ministral3`，16 层、hidden_size 2048、24 Q heads、8 KV heads，BF16；配置明确 `is_causal=false`、`pooling=avg`。
- 上游参考实现已包含 `EmbeddingNemotron3Model`：继承 `Ministral3ForCausalLM`、设置所有本地 attention 为 `ENCODER_ONLY`、使用 `_FP32Pooler(MEAN, normalize=True)`，并兼容裸 backbone 权重前缀。
- 上游已有端到端小模型和真实权重测试；Ascend 仓库当前模型目录未发现 Nemotron3 embedding 实现，因此需要同步参考实现及必要配置/注册逻辑，或确认相关实现已通过通用模型注册自动发现。

### Step 3 - 适配与验证
- 已纠正目标仓库：所有适配产物和测试修改均在 `/workspace/ascend_sglang_dev/sglang` 完成。
- 目标仓库主分支已包含 Nemotron3 专用模型、配置识别、embedding spec 和 model override；Ascend 分支的同名文件为其较旧副本，仅注释等小差异或缺少注册逻辑，不能整文件覆盖。
- 已向 `/sglang/test/registered/prefill_only/test_nemotron3_embedding.py` 增加 NPU CI 注册和 BF16 NPU 用例。
- 实际 NPU 测试入口被环境包版本阻塞：已安装 `sgl_kernel_npu==2026.5.1` 缺少 `sgl_kernel_npu.operators.attention`，目标仓库当前代码在导入 DCP 模块时直接依赖该路径。

### Step 4 - 迁移完成
- 无需新增或修改模型适配类：上游目标仓库已是 direct_use 可运行实现。
- 目标改动仅为 NPU 测试注册和 BF16 用例，避免与旧 Ascend 仓库整文件冲突。


### 实验目录同步

- 以 SGLang 仓库内的 `nemotron3-embed-npu-workspace/` 为准。之前的路径是历史环境记录，两份脚本均由自身位置定位仓库。
- 当前分支为 `feat/nemotron3-embed-ascend-a3`。已修复提交 `c7d7be8` 中 Nemotron 测试的合并冲突标记，继续沿用开发机记录中的 kernel 包版本阻塞。
