#!/usr/bin/env bash
set -euo pipefail

SGLANG_DIR="/workspace/ascend_sglang_dev/sglang"
TEST_FILE="$SGLANG_DIR/test/registered/prefill_only/test_nemotron3_embedding.py"

cd "$SGLANG_DIR"
export PYTHONPATH="$SGLANG_DIR/python:${PYTHONPATH:-}"

python "$TEST_FILE" TestNemotron3Embedding.test_fp32_torch_native_matches_hf
python "$TEST_FILE" TestNemotron3Embedding.test_bf16_npu_matches_hf
