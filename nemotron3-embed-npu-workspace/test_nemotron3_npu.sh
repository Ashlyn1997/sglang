#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SGLANG_DIR="$(cd "${SGLANG_REPO:-$SCRIPT_DIR/..}" && pwd)"
TEST_FILE="$SGLANG_DIR/test/registered/prefill_only/test_nemotron3_embedding.py"

cd "$SGLANG_DIR"
export PYTHONPATH="$SGLANG_DIR/python${PYTHONPATH:+:$PYTHONPATH}"

python3 -c 'import torch, torch_npu; assert torch.npu.is_available(), "No Ascend NPU is visible"'
python3 "$TEST_FILE" TestNemotron3Embedding.test_bf16_ascend_matches_hf -v
